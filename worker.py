"""Worker loop: claim a job, run its adapter, validate, upload, update the ledger.

One process = one worker. Run several for parallelism — `registry.claim_next_job` is
safe under concurrent workers by construction (single atomic UPDATE...RETURNING), so
this file doesn't need its own locking. This is the "async jobs, not one long-running
script" requirement from the brief: the unit of work is a claimed row, not a process
that owns a whole model/language run from start to finish like run_script.py did.

Real-corpus sources (bonafide) and TTS sources (synthetic) run through the exact same
pipeline below — validate, standardize, upload, index — because both adapters honor
the same Generator.generate() -> MetaData contract. The only branch is which registry
their adapter class comes from.

Global variables:
    TTS_ADAPTERS: Merged lookup of every synthetic adapter — OS_REGISTRY,
        C_REGISTRY, and HF_TTS_REGISTRY flattened into one name -> class map.
        Real-corpus adapters stay separate in REAL_CORPUS_REGISTRY, since
        that's the one branch this file makes.
    DEFAULT_MODEL_VARIANT: adapter_key -> model name to use when a job doesn't
        name one. Only ElevenLabs needs an entry: other adapters swallow
        `model_name` via **kwargs, but ElevenLabs requires a real model id and
        its adapter_key isn't one.
    TRANSIENT_MARKERS: Substrings marking an error as worth retrying. Anything
        unrecognized is treated as permanent on purpose — blind retries are the
        failure mode this design avoids.
    _ADAPTER_CACHE: (source_id, voice_id) -> live adapter instance, held for
        the life of the process. Self-hosted models load multi-GB checkpoints
        in `__init__`, so rebuilding one per job instead of per distinct voice
        was pure waste.

This module defines no classes.
"""
import argparse
import os
import shutil
import signal
import tempfile
import threading
import time
import traceback
from typing import Dict, Optional

from dotenv import load_dotenv
load_dotenv()

import registry as reg
import s3_writer as s3w
from held_out_config import split_for_held_out
from base import Generator
from validator import validate_audio, standardize_audio, STANDARD_SAMPLE_RATE
from c_models import C_REGISTRY
from os_models import OS_REGISTRY
from real_corpus_adapter import REAL_CORPUS_REGISTRY
from real_ingest_adapter import INGEST_REGISTRY
from hf_tts_adapter import HF_TTS_REGISTRY

TTS_ADAPTERS = {**OS_REGISTRY, **C_REGISTRY, **HF_TTS_REGISTRY}

# Most adapters ignore `model_name` entirely (bark/vallex/chatterbox/capacitron/deepgram
# all swallow it via **kwargs) so defaulting it to the adapter_key is harmless for them.
# ElevenLabs is the one exception — it requires an actual ELEVENLABS_MODEL_MAP key, and
# "elevenlabs" (the adapter_key) isn't one, so it must default to a real model id instead.
DEFAULT_MODEL_VARIANT = {"elevenlabs": "eleven_multilingual_v2"}

# GPU-memory-exhaustion symptoms specifically — kept as its own tuple (not just
# inline in TRANSIENT_MARKERS) because _handle_job_exception also uses this
# exact subset to decide whether it's worth evicting a warm cached backend to
# free room for a retry; a network-timeout-flavored transient failure has
# nothing to do with GPU memory, and evicting a perfectly good cache entry for
# one would just waste it for no benefit.
MEMORY_PRESSURE_MARKERS = (
    # CUDA OOM under >1 worker per physical GPU (multi-worker-per-GPU scale-up)
    # is often sibling-process VRAM contention, not the model being too large —
    # observed live: hf-seamless-m4t-medium quarantined while two neighbors on
    # the same GPU were holding ~20GB combined, leaving only MBs free. Treating
    # it as transient lets mark_job_failed's existing backoff-retry-up-to-
    # max_retries path give it a fair shot once a neighbor frees memory, while
    # still quarantining models that are genuinely too large once retries run out.
    "cuda out of memory", "out of memory", "outofmemoryerror",
    # Same GPU-full condition can surface as a lower-level allocator failure
    # instead of torch's own OutOfMemoryError, depending on which CUDA call
    # happens to fail first — observed live right after a plain OOM on the
    # same job's prior attempt. Narrow to ALLOC_FAILED specifically (not a
    # blanket "cublas" match): other cuBLAS statuses like ARCH_MISMATCH or
    # NOT_SUPPORTED mean a genuine incompatibility, not exhausted memory, and
    # must stay permanent.
    "cublas_status_alloc_failed",
)

TRANSIENT_MARKERS = (
    "timeout", "timed out", "connection reset", "connection aborted",
    "temporarily unavailable", "service unavailable", "429", "rate limit",
    "too many requests", "econnreset", "connection refused", "read timed out",
    "409", "already_running", "conflict", "please retry",
    # Generic server-side HTTP failures (Deepgram/OpenAI-compat/etc. adapters
    # surface these as bare "API error 5xx" text) — a one-off backend hiccup,
    # not a permanent problem with the request, so worth a retry.
    "500", "502", "503", "504", "internal server error", "bad gateway",
    "gateway timeout", "server error", "overloaded",
    # Anthropic returns a 400 (not 429) for an exhausted account-level
    # usage/spend cap — a real incident hit this: every hf_tts recipe-writing
    # LLM call started failing the same way, and without this marker,
    # classify_error treated it as permanent, permanently quarantining
    # perfectly good models over a temporary billing-side outage instead of
    # an actual problem with those models.
    "api usage limit", "usage limits",
    *MEMORY_PRESSURE_MARKERS,
)

# Hard ceiling on one job's model-resolve+synthesize call. Without this, a
# single model whose generation code hangs (infinite loop, deadlocked native
# extension, etc.) blocks this worker forever — every remaining job behind it
# in the queue silently never runs, with no crash and no error to notice.
# Must exceed tts_env.py's own inner timeouts (TTS_ENV_LOAD_TIMEOUT=1800s +
# TTS_ENV_SYNTH_TIMEOUT=900s, paid in full on a fresh model's first job on this
# worker) — otherwise this outer alarm fires first and rips the isolated-env
# subprocess out from under a load that was actually still legitimately
# progressing, rather than letting the inner timeout self-clean and report a
# normal, retryable error. 2700s = 1800+900, the real worst-case inner budget.
JOB_TIMEOUT_SECONDS = int(os.getenv("JOB_TIMEOUT_SECONDS", "2700"))


class JobTimeoutError(Exception):
    pass


def _raise_timeout(signum, frame):
    raise JobTimeoutError(f"job exceeded {JOB_TIMEOUT_SECONDS}s time limit")


# SIGALRM doesn't exist on Windows, and signal.signal() only works from the
# main thread everywhere — without this guard, the timeout install below would
# raise on the very first job on an unsupported worker, get misclassified as a
# permanent failure, and quarantine every job that source is ever given, which
# reads like an obscure per-model bug rather than "the timeout guard itself
# can't run here."
_JOB_TIMEOUT_SUPPORTED = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()


_SECRET_CONFIG_KEYS = {"api_key", "apikey", "token", "auth_token", "authorization", "secret"}


def _redact_secrets(config: dict) -> dict:
    """A job's generation_config can carry an adapter's real credential (e.g.
    openai_tts's api_key) for use at synthesis time — but this same dict gets
    written verbatim into the S3 metadata.json sidecar and master_meta_data.csv,
    which would persist that credential in plaintext to shipped dataset
    artifacts. Redact known secret-shaped keys before anything gets persisted;
    the unredacted config is still used for the actual adapter call."""
    return {
        k: ("***REDACTED***" if k.lower() in _SECRET_CONFIG_KEYS and v else v)
        for k, v in config.items()
    }


def _is_mms_hf_model(source_row) -> bool:
    blob = " ".join(
        str(source_row[key] or "")
        for key in ("source_id", "name", "source_url")
    ).lower()
    return "mms-tts" in blob or "facebook/mms" in blob


def _prepare_tts_text(
    text: str,
    *,
    utterance_kind: str,
    adapter_key: str,
    source_row,
) -> str:
    if utterance_kind == "single":
        # Genuinely one word/phrase, not padded — validator.py exempts this
        # kind from the multi-word minimum-duration floor instead of forcing
        # repetition to hit a duration that isn't meaningful for single-word
        # audio in the first place.
        return (text or "").strip()
    if utterance_kind != "near_silent" or adapter_key != "hf_tts":
        return text
    if not _is_mms_hf_model(source_row):
        return text
    # MMS tokenizers fail on vowel-only filler; keep short Latin lexical anchors.
    unit = "well mm hmm "
    return (unit * 20).strip()


def _safe_split_for_held_out(dimension: str, value: Optional[str]) -> str:
    """split_for_held_out(), but never lets a missing/malformed held-out
    config file fail an otherwise-successful synthesis — this runs on every
    sample's hot path, unlike its other callers (manifest.py/eval_report.py)
    which only run it a few times per manifest build."""
    try:
        return split_for_held_out(dimension, value)
    except Exception as exc:
        print(f"  [warn] split_for_held_out({dimension!r}) skipped: {exc}")
        return "train"


def _maybe_purge_source_cache(
    worker_id: str,
    *,
    source,
    generation_config: dict,
    pipeline_run_id: Optional[str],
    db_path: str,
) -> None:
    if not pipeline_run_id:
        return
    if os.getenv("PURGE_MODEL_CACHE", "1").strip().lower() in ("0", "false", "no"):
        return
    # A 'claimed'/'running' row means some worker process, right now, has this
    # source's weights loaded and is mid-synthesis — with multiple workers per
    # machine, that can be a SIBLING worker, not this one. Deleting the cache
    # out from under it is a real race, so this check alone must never be
    # bypassed regardless of the source's pause status.
    inflight = reg.count_source_inflight_jobs_in_run(source["source_id"], pipeline_run_id, db_path)
    if inflight > 0:
        return
    active = reg.count_source_active_jobs_in_run(source["source_id"], pipeline_run_id, db_path)
    current = reg.get_source(source["source_id"], db_path=db_path)
    still_claimable = bool(current) and current["status"] in ("approved", "integrated")
    if active > 0 and still_claimable:
        return
    # If the source got paused (circuit breaker, Hub-access error, etc.) its
    # remaining jobs stay 'pending' forever — they'll never be claimed again,
    # so `active > 0` alone would keep this model's weights resident in GPU
    # memory for the rest of the worker process, starving every later model.
    # Safe to bypass here now that the inflight check above already ruled out
    # anyone actually using this source's cache at this exact moment.
    model_id = (
        generation_config.get("hf_model_id")
        or source["name"]
        or ""
    )
    if source["adapter_key"] != "hf_tts" or "/" not in str(model_id):
        return
    from model_cache import purge_model_cache

    print(f"[{worker_id}] purging local cache for {model_id}")
    purge_model_cache(str(model_id), source_id=source["source_id"])


def classify_error(exc: Exception) -> str:
    """Only known-transient failure signatures get retried; everything else defaults
    to permanent. That default is deliberate — an unrecognized error retrying blindly
    is exactly the "fall into a retry loop" failure mode we're avoiding."""
    if isinstance(exc, JobTimeoutError):
        # Same reasoning as the CUDA-OOM transient marker below: a timeout is often
        # sibling-worker contention (GPU busy, isolated-env install queued behind
        # another job) rather than this model being genuinely broken, so it deserves
        # the same bounded-retry-then-quarantine treatment, not an instant permanent
        # quarantine on the very first slow attempt. TRANSIENT_MARKERS' string match
        # can't catch this — the message is "job exceeded Ns time limit", which
        # contains neither "timeout" nor "timed out".
        return "transient"
    msg = str(exc).lower()
    return "transient" if any(marker in msg for marker in TRANSIENT_MARKERS) else "permanent"


# Adapters are cached per (source_id, voice_id) for the life of a worker process.
# Self-hosted models load multi-GB checkpoints in __init__ — rebuilding one per job
# (as opposed to per distinct voice) was pure waste. This also happens to fix real-corpus
# correctness: each real_corpus source has voice_id=None for every job, so all its jobs
# now share one cached streaming cursor instead of each re-pulling a fresh iterator
# (which was silently re-fetching row 0 every time instead of advancing).
_ADAPTER_CACHE: Dict[tuple, Generator] = {}


def _build_adapter(source_row, job_row, tmp_dir: str, generation_config: dict):
    cache_key = (source_row["source_id"], job_row["voice_id"])
    if cache_key in _ADAPTER_CACHE:
        return _ADAPTER_CACHE[cache_key]

    if source_row["source_type"] == "real_corpus":
        adapter_key = source_row["adapter_key"]
        if adapter_key == "ingest_manifest":
            return INGEST_REGISTRY["ingest_manifest"](
                tmp_save_dir=tmp_dir,
                manifest_path=generation_config.get("manifest_path")
                or os.getenv("INGEST_MANIFEST_CSV"),
                stream_index=generation_config.get("stream_index", 0),
                language_label=generation_config.get("language_label", "unknown"),
            )
        hf_dataset = generation_config.get("hf_dataset") or adapter_key
        adapter = REAL_CORPUS_REGISTRY["hf_streamed"](
            tmp_save_dir=tmp_dir,
            hf_dataset=hf_dataset,
            hf_config=generation_config.get("hf_config"),
            hf_split=generation_config.get("hf_split", "train"),
            text_column=generation_config.get("text_column", "sentence"),
            language_label=generation_config.get("language_label", "unknown"),
            trust_remote_code=bool(generation_config.get("trust_remote_code")),
        )
        _ADAPTER_CACHE[cache_key] = adapter
        return adapter

    adapter_cls = TTS_ADAPTERS.get(source_row["adapter_key"])
    if adapter_cls is None:
        raise KeyError(f"no adapter registered for adapter_key={source_row['adapter_key']!r}")
    init_kwargs = dict(
        tmp_save_dir=tmp_dir,
        voice_id=job_row["voice_id"],
        model_name=generation_config.get("model_variant") or DEFAULT_MODEL_VARIANT.get(
            source_row["adapter_key"], source_row["adapter_key"]),
        el_voice_id=generation_config.get("el_voice_id"),
        voice_type=generation_config.get("voice_type"),
        accent=generation_config.get("accent", "unknown"),
    )
    if source_row["adapter_key"] == "openai_tts":
        init_kwargs.update(
            api_url=generation_config.get("api_url"),
            api_key=generation_config.get("api_key"),
            request_style=generation_config.get("request_style"),
            tts_model=generation_config.get("tts_model"),
        )
    if source_row["adapter_key"] == "hf_tts":
        init_kwargs["hf_model_id"] = (
            generation_config.get("hf_model_id")
            or source_row["name"]
            or source_row["adapter_key"]
        )
        init_kwargs["language"] = generation_config.get("language_label") or "Auto"
    adapter = adapter_cls(**init_kwargs)
    _ADAPTER_CACHE[cache_key] = adapter
    return adapter


def _handle_job_exception(
    worker_id: str,
    job,
    source,
    generation_config: dict,
    exc: Exception,
    db_path: str,
) -> str:
    """Shared cleanup for any exception during a job's generate-or-upload phase:
    classify, pause the source on a Hub-access denial, drop/reap a wedged hf_tts
    runtime, record the failure, and purge the source's cache once idle. Used by
    both a failed adapter.generate() call and a failed post-generate step
    (validate/standardize/S3-upload/DB-persist) — a post-generate exception used
    to propagate uncaught out of process_one_job entirely, where run_worker's
    outer `except Exception: traceback.print_exc()` treated it identically to
    "nothing claimable": no mark_job_failed, no error_reason recorded, no
    runtime/cache cleanup, and the resulting idle_ticks increment could even trip
    the "queue drained" early-exit after a handful of unrelated upload hiccups.
    """
    error_class = classify_error(exc)
    # Gated Hub / missing HF_TOKEN cannot be healed by retries — pause intake.
    try:
        from hf_tts_solver import is_hub_access_error
        if is_hub_access_error(exc):
            error_class = "permanent"
            reg.set_source_status(
                source["source_id"], "paused",
                reason=f"hub_access_denied: {exc}", db_path=db_path,
            )
            print(
                f"[{worker_id}] paused {source['source_id']} — Hub access denied "
                f"(accept access + set HF_TOKEN, then re-run)"
            )
    except Exception:
        pass
    # A failed synthesis call leaves its warm cached runtime exactly as
    # it was — hf_tts_solver.resolve_tts_backend() only resolves a model
    # once and then reuses that same subprocess for every later job, and
    # nothing evicts it just because one call to it failed. Observed
    # live: a single OOM'd synthesis call left its subprocess resident
    # (still holding several GB of GPU memory) while later jobs for the
    # same model kept getting routed back to that same wedged process —
    # every worker on the machine accumulated one of these over time,
    # compounding until the whole GPU filled up. Dropping the cache
    # entry here means the next job for this model gets a fresh
    # resolve instead of reusing whatever this one left behind.
    if source["adapter_key"] == "hf_tts":
        try:
            from hf_tts_solver import drop_resolved_backend

            model_id = generation_config.get("hf_model_id") or source["name"]
            if model_id:
                drop_resolved_backend(str(model_id))
        except Exception as drop_exc:
            print(f"[{worker_id}] drop_resolved_backend failed: {drop_exc}")
        # Belt-and-suspenders on top of the cache-drop above: a live
        # incident showed the isolated-env child process itself
        # sometimes outliving both this exception handler and
        # RecipeWorker's own close() — see tts_env.py's
        # reap_orphaned_recipe_workers docstring for why a centralized
        # sweep exists instead of relying solely on every call site
        # getting its own cleanup exactly right. MUST pass the currently-warm
        # PIDs as protected: this worker can legitimately have a second,
        # unrelated model's backend cached and warm (MAX_WARM_TTS_BACKENDS)
        # at the same time this one failed — without excluding it, a sweep
        # here would kill that perfectly good sibling backend too.
        try:
            from hf_tts_solver import currently_warm_pids
            from tts_env import reap_orphaned_recipe_workers

            reap_orphaned_recipe_workers(protected_pids=currently_warm_pids())
        except Exception as reap_exc:
            print(f"[{worker_id}] reap_orphaned_recipe_workers failed: {reap_exc}")
        # Breaks a real deadlock observed live: this worker's warm-backend
        # cache only ever evicts on a NEW model's successful resolve, but if
        # the cache is already full of large models, a genuinely different
        # model can never succeed (no GPU room), so it can never reach that
        # path — the stale cache just sits there forever, and every other
        # model this worker's queue asks for keeps failing the exact same
        # way. Narrowly gated to GPU-memory-flavored failures specifically
        # (not e.g. a rate-limit transient, which evicting a cache entry
        # wouldn't help and would just waste it for nothing) and to a full
        # cache specifically (drop_resolved_backend above already removed
        # THIS model's own entry if it had one, so len(_RESOLVED) here
        # reflects only the other, still-cached models).
        if any(marker in str(exc).lower() for marker in MEMORY_PRESSURE_MARKERS):
            try:
                from hf_tts_solver import evict_oldest_warm_backend_if_full

                evicted = evict_oldest_warm_backend_if_full()
                if evicted:
                    print(
                        f"[{worker_id}] evicted warm backend {evicted!r} to free "
                        f"GPU room after memory-pressure failure for {model_id}"
                    )
            except Exception as evict_exc:
                print(f"[{worker_id}] evict_oldest_warm_backend_if_full failed: {evict_exc}")
    new_status = reg.mark_job_failed(
        job["job_id"], f"{type(exc).__name__}: {exc}", error_class, db_path=db_path
    )
    print(f"[{worker_id}] {job['job_id']} -> {new_status}: {exc}")
    # A source that fails every attempt (circuit breaker trips before it
    # ever succeeds once) would otherwise never hit the cache-purge check
    # below, since that used to only run on the success path — leaving
    # its GPU memory and disk cache (HF weights + isolated venv) stuck for
    # the rest of the process even though it's now permanently paused.
    _maybe_purge_source_cache(
        worker_id,
        source=source,
        generation_config=generation_config,
        pipeline_run_id=job["pipeline_run_id"],
        db_path=db_path,
    )
    return new_status


def process_one_job(
    worker_id: str,
    *,
    pipeline_run_id: Optional[str] = None,
    db_path: str = reg.DB_PATH,
) -> Optional[str]:
    """Claims and fully processes one job. Returns the terminal job status, or None
    if there was nothing claimable."""
    job = reg.claim_next_job(
        worker_id=worker_id,
        pipeline_run_id=pipeline_run_id,
        db_path=db_path,
    )
    if job is None:
        return None

    # A claimed job that fails here (bad source_id, corrupt generation_config
    # JSON) used to propagate straight out of process_one_job — run_worker's
    # broad except treats that identically to "queue is empty", and the job
    # is left stuck in 'claimed' with no error_reason recorded at all, only
    # recoverable after reset_stale_running's 900s timeout, whereupon it fails
    # the exact same way again. Handling it here records a real reason and
    # reaches a terminal status immediately instead of silently looping.
    source = reg.get_source(job["source_id"], db_path=db_path)
    if source is None:
        return reg.mark_job_failed(
            job["job_id"], f"unknown source_id: {job['source_id']!r}", "permanent", db_path=db_path
        )
    try:
        generation_config = __import__("json").loads(job["generation_config"] or "{}")
    except Exception as exc:
        return reg.mark_job_failed(
            job["job_id"], f"corrupt generation_config: {exc}", "permanent", db_path=db_path
        )
    reg.mark_job_running(job["job_id"], db_path=db_path)

    # A worker that crashed after uploading+validating a sample but before
    # calling mark_job_succeeded leaves the job stuck in 'claimed'/'running'
    # until reset_stale_running's 900s timeout resets it to 'pending' — a
    # fresh claim would then blindly re-synthesize and re-upload, discarding
    # real GPU work that already succeeded. Checking for an already-passed
    # sample (not raw S3 existence, which a FAILED validation also writes to)
    # lets a genuine re-attempt still happen when the prior try actually
    # failed, while skipping pure re-work for one that didn't.
    with reg.get_conn(db_path) as conn:
        existing = conn.execute(
            "SELECT 1 FROM samples WHERE job_id=? AND validation_status='passed'",
            (job["job_id"],),
        ).fetchone()
    if existing is not None:
        # mark_job_succeeded returns None on success — run_worker's loop treats
        # a None return identically to "nothing claimable" and would count
        # this as an idle tick, prematurely exiting after a run of skips. Must
        # return an actual status string here, same as mark_job_failed does.
        reg.mark_job_succeeded(job["job_id"], db_path=db_path)
        return "succeeded"

    tmp_dir = tempfile.mkdtemp(prefix=f"job_{job['job_id']}_")
    try:
        with reg.get_conn(db_path) as conn:
            transcript_row = conn.execute(
                "SELECT * FROM transcripts WHERE transcript_id=?", (job["transcript_id"],)
            ).fetchone()

        utterance_kind = generation_config.get("utterance_kind") or (
            transcript_row["utterance_kind"] if transcript_row else "normal"
        )
        adapter = _build_adapter(source, job, tmp_dir, generation_config)
        # A cached adapter still has a prior job's (now-deleted) tmp_dir baked in
        # from construction — every adapter reads self.tmp_dir fresh inside
        # generate(), so retargeting it per job is enough, no need to rebuild.
        adapter.tmp_dir = tmp_dir
        # Same reasoning as tmp_dir above: _build_adapter's _ADAPTER_CACHE is
        # keyed by (source_id, voice_id) and reused across jobs, but
        # requested_speed is a per-JOB value (see speed_planning.py) — setting
        # it post-construction on every call, not baking it into __init__,
        # means a cached adapter always reflects the CURRENT job's speed, not
        # whichever job happened to construct it first. A harmless no-op
        # attribute set for adapters that don't read it.
        adapter.requested_speed = generation_config.get("requested_speed", 1.0)
        tts_text = _prepare_tts_text(
            transcript_row["text"],
            utterance_kind=utterance_kind,
            adapter_key=source["adapter_key"],
            source_row=source,
        )
        # Hard timeout around the actual generate call only — a hung model
        # must not be able to block every remaining job in the queue forever.
        # Skipped (not enforced) where the platform/thread can't support it,
        # rather than crashing every job on an unsupported worker.
        if _JOB_TIMEOUT_SUPPORTED:
            old_handler = signal.signal(signal.SIGALRM, _raise_timeout)
            signal.alarm(JOB_TIMEOUT_SECONDS)
        try:
            meta = adapter.generate(transcript=tts_text, idx=job["job_id"])
        finally:
            if _JOB_TIMEOUT_SUPPORTED:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

        # Real-corpus adapters produce their own transcript; backfill the placeholder.
        if source["source_type"] == "real_corpus" and meta.src_text:
            reg.update_transcript_text(job["transcript_id"], meta.src_text, db_path=db_path)

        # Suffixed with this machine's tag (s3_writer.machine_tag) so two VMs
        # can never collide on the same S3 key even if they independently
        # compute the identical job_id — see machine_tag()'s docstring for
        # why that's a real, not theoretical, risk under cross-machine
        # reconciliation. job_id itself deliberately stays untouched (it's
        # the DB claim/retry key, and re-running the SAME job on the SAME
        # machine must still re-derive the same id).
        sample_id = f"smp_{job['job_id'][4:]}_{s3w.machine_tag()}"
        result = validate_audio(meta.local_path, utterance_kind=utterance_kind)

        bucket = s3w.bucket_name()
        # Make S3 prefixing deterministic even if subprocess env vars drift.
        dataset_version_for_s3 = generation_config.get("dataset_version") or os.getenv("DATASET_VERSION") or s3w.DATASET_VERSION
        # Prefer voice_id as the model= partition so Deepgram (and similar) land under
        # model=aura-2-asteria-en/ etc. instead of a single model=deepgram/ dump.
        # For the generic hf_tts adapter, partition by the real Hub repo id instead —
        # otherwise every distinct Hugging Face model collapses into model=hf_tts/.
        model_folder = s3w.model_partition(
            adapter_key=source["adapter_key"],
            voice_id=job["voice_id"],
            hf_model_id=source["name"] if source["adapter_key"] == "hf_tts" else None,
        )
        raw_prefix = s3w.raw_prefix(
            provider=source["provider"] or source["adapter_key"],
            model=model_folder,
            language=generation_config.get("language_label", "unknown"),
            sample_id=sample_id,
            dataset_version=dataset_version_for_s3,
            generation_config=generation_config,
        )
        raw_key = f"{raw_prefix}/original.wav"
        raw_meta_key = f"{raw_prefix}/metadata.json"

        raw_upload = s3w.put_file(raw_key, meta.local_path, bucket=bucket)
        sidecar = {
            "sample_id": sample_id, "job_id": job["job_id"], "source_id": source["source_id"],
            "data_class": source["data_class"], "transcript_id": job["transcript_id"],
            "transcript_text": getattr(meta, "src_text", None) or "",
            "voice_id": job["voice_id"], "model_partition": model_folder,
            "hf_dataset": getattr(meta, "model", None) if source["source_type"] == "real_corpus" else None,
            "generation_config": _redact_secrets({
                **generation_config,
                **(
                    {"hf_dataset": source["adapter_key"]}
                    if source["source_type"] == "real_corpus"
                    else {}
                ),
            }),
            "validation": vars(result), "raw_checksum_sha256": raw_upload["checksum_sha256"],
        }
        s3w.put_json(raw_meta_key, sidecar, bucket=bucket)

        # Keep master_meta_data.csv current (HF, Deepgram, ElevenLabs, …) without a
        # separate organize pass. Best-effort — upload success is not blocked on CSV.
        try:
            import master_metadata as mm

            mm.upsert_row_from_sidecar(sidecar, raw_meta_key, bucket=bucket, quiet=True)
        except Exception as exc:
            print(f"[{worker_id}] master_meta upsert warn: {exc}")

        if not result.passed:
            quarantine_key = s3w.quarantine_key("validation_failed", sample_id, "original.wav")
            s3w.put_file(quarantine_key, meta.local_path, bucket=bucket)
            reg.upsert_sample(
                sample_id=sample_id, job_id=job["job_id"], source_id=source["source_id"],
                transcript_id=job["transcript_id"], data_class=source["data_class"],
                s3_raw_uri=raw_upload["s3_uri"], duration=result.duration_sec,
                sample_rate=result.sample_rate, validation_status="failed",
                validation_failure_reason="; ".join(result.failure_reasons), db_path=db_path,
            )
            return reg.mark_job_failed(
                job["job_id"], "; ".join(result.failure_reasons), "permanent", db_path=db_path
            )

        std_path = os.path.join(tmp_dir, f"{sample_id}_std.wav")
        std_info = standardize_audio(meta.local_path, std_path, STANDARD_SAMPLE_RATE)
        std_prefix = s3w.standardized_prefix(
            sample_rate=STANDARD_SAMPLE_RATE,
            language=generation_config.get("language_label", "unknown"),
            model=model_folder,
            dataset_version=dataset_version_for_s3,
            generation_config=generation_config,
        )
        std_key = f"{std_prefix}/{sample_id}.wav"
        std_upload = s3w.put_file(std_key, std_path, bucket=bucket)
        # The standardized sidecar must reflect the actually-shipped standardized
        # WAV (resampled/downmixed), not a byte-identical copy of the raw
        # sidecar's pre-resample validation stats — otherwise a consumer reading
        # this file sees the raw file's duration/sample_rate/channels, not the
        # standardized one it's sitting next to.
        std_sidecar = {
            **sidecar,
            "validation": {
                **sidecar["validation"],
                "duration_sec": std_info["duration_sec"],
                "sample_rate": std_info["sample_rate"],
                "channels": std_info["channels"],
            },
        }
        s3w.put_json(f"{std_prefix}/{sample_id}.json", std_sidecar, bucket=bucket)

        # Measured (not requested) speed -- word_count is already stored on the
        # transcript row at generation time (registry.add_transcript), so this
        # needs no new query. NULL when duration is missing/zero rather than a
        # divide-by-zero; see speed_planning.py for why measured beats
        # requested for actually catching an adapter that silently ignores its
        # speed parameter.
        measured_wpm = None
        if transcript_row and std_info["duration_sec"]:
            measured_wpm = round(transcript_row["word_count"] / (std_info["duration_sec"] / 60.0), 1)
        # Generalized unseen-split tagging (held_out_config.py), computed at
        # generation time rather than left solely to manifest.py's catch-up
        # pass — so a dataset already knows its unseen-model/provider/language
        # splits the moment a sample lands, not after a separate rebuild.
        # Never let a missing/malformed held-out config fail an otherwise-
        # successful synthesis: each dimension independently falls back to
        # "train" (load_held_out_config's own default for an unlisted value)
        # on any error.
        split_held_out = _safe_split_for_held_out("source", source["source_id"])
        split_held_out_provider = _safe_split_for_held_out(
            "provider", source["provider"] or source["adapter_key"]
        )
        split_held_out_language = _safe_split_for_held_out(
            "language", generation_config.get("language_label")
        )
        reg.upsert_sample(
            sample_id=sample_id, job_id=job["job_id"], source_id=source["source_id"],
            transcript_id=job["transcript_id"], data_class=source["data_class"],
            s3_raw_uri=raw_upload["s3_uri"], s3_standardized_uri=std_upload["s3_uri"],
            duration=std_info["duration_sec"], sample_rate=std_info["sample_rate"],
            quality_score=1.0 - (result.clipping_pct + result.silence_pct) / 200.0,
            validation_status="passed", measured_wpm=measured_wpm,
            split_held_out=split_held_out,
            split_held_out_provider=split_held_out_provider,
            split_held_out_language=split_held_out_language,
            db_path=db_path,
        )
        reg.mark_job_succeeded(job["job_id"], db_path=db_path)
        _maybe_purge_source_cache(
            worker_id,
            source=source,
            generation_config=generation_config,
            pipeline_run_id=job["pipeline_run_id"],
            db_path=db_path,
        )
        return "succeeded"
    except Exception as exc:
        # Covers both a failed adapter.generate() call and a failed post-generate
        # step (validate/standardize/S3-upload/DB-persist) — see
        # _handle_job_exception's docstring for why both must funnel through the
        # same cleanup instead of only the generate() call being guarded.
        return _handle_job_exception(worker_id, job, source, generation_config, exc, db_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        # In-process model resolution (transformers.pipeline/Auto*) leaves GPU
        # memory resident for the rest of this worker's lifetime — one long-lived
        # worker processes every job for many different models in sequence, so
        # unreleased VRAM from earlier models can starve later ones (observed as
        # "recipe process died during synth" / CUDA OOM on otherwise-good models).
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def run_worker(
    worker_id: str,
    max_jobs: Optional[int] = None,
    idle_sleep: float = 2.0,
    db_path: str = reg.DB_PATH,
    stale_after_seconds: int = 900,
    pipeline_run_id: Optional[str] = None,
) -> None:
    reset = reg.reset_stale_running(stale_after_seconds=stale_after_seconds, db_path=db_path)
    if reset:
        print(f"[{worker_id}] reset {reset} stale claimed/running job(s)")

    processed = 0
    idle_ticks = 0
    while max_jobs is None or processed < max_jobs:
        try:
            status = process_one_job(
                worker_id,
                pipeline_run_id=pipeline_run_id,
                db_path=db_path,
            )
        except Exception:
            traceback.print_exc()
            status = None
        if status is None:
            idle_ticks += 1
            if idle_ticks > 3:
                break  # queue drained (or nothing claimable) — exit, don't spin forever
            time.sleep(idle_sleep)
            continue
        idle_ticks = 0
        processed += 1
        print(f"[{worker_id}] job {processed}: {status}")

    closed = reg.close_idle_pipeline_runs(db_path=db_path)
    if closed:
        print(f"[{worker_id}] closed {closed} idle pipeline run(s)")


def parse_args():
    p = argparse.ArgumentParser(description="Claim-and-process worker loop.")
    p.add_argument("--worker-id", default=f"worker-{os.getpid()}")
    p.add_argument("--max-jobs", type=int, default=None)
    p.add_argument("--idle-sleep", type=float, default=2.0)
    p.add_argument("--stale-after-seconds", type=int, default=900)
    p.add_argument("--pipeline-run-id", default=None, help="Only process jobs from this pipeline run")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_worker(
        args.worker_id,
        max_jobs=args.max_jobs,
        idle_sleep=args.idle_sleep,
        stale_after_seconds=args.stale_after_seconds,
        pipeline_run_id=args.pipeline_run_id,
    )
