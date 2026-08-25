"""Provider run profiles and orchestration (plan -> worker -> manifest).

Each `python -m pipeline run <source>` invocation lands here: the source is
resolved to a profile, its prerequisites are checked, quarantined jobs from
earlier runs are requeued, new jobs are planned, a worker drains the queue, and
the master metadata and manifests are rebuilt.

Global variables:
    SOURCES: CLI source name -> run profile. Each profile carries a human
        `label`, a `kind` ("tts" synthetic or "hf" bonafide corpus), the
        `targets` it expands to as (source_id, adapter_key) pairs, the env vars
        it `requires`, and an optional `hint` shown when those are missing.
        Anything not listed here is looked up in the registry instead, which is
        how auto-discovered Hub models run without being hardcoded.
    SOURCE_ID_ALIASES: Registry source_id -> the CLI name in SOURCES, so a run
        can be requested by either.
    _HTTP_TTS_HINT: Message shown when an HTTP-backed adapter is selected but
        no TTS server is reachable.

This module defines no classes.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

from dotenv import load_dotenv

load_dotenv()

import registry as reg
import s3_writer as s3w
from balance_planning import balance_plan, parse_languages
from bulk_seed_transcripts import seed_bulk_transcripts
from manifest import build_manifests
from seed_registry import seed_sources
from transcript_planning import (
    allocate_transcripts_for_sources,
    planning_tags,
    pool_size_for_allocation,
    select_transcript_pool,
)
from voice_planning import GENDER_NEUTRAL_MODELS, assign_voices_to_transcripts, resolve_voices
from worker import run_worker

SOURCES: dict[str, dict] = {
    "elevenlabs": {
        "label": "ElevenLabs Multilingual v2",
        "kind": "tts",
        "targets": (("elevenlabs-v2", "elevenlabs"),),
        "requires": ("ELEVENLABS_API_KEY", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "deepgram": {
        "label": "Deepgram Aura-2",
        "kind": "tts",
        "targets": (("deepgram-aura2", "deepgram"),),
        "requires": ("DEEPGRAM_API_KEY", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "api": {
        "label": "ElevenLabs + Deepgram",
        "kind": "tts",
        "targets": (
            ("elevenlabs-v2", "elevenlabs"),
            ("deepgram-aura2", "deepgram"),
        ),
        "requires": (
            "ELEVENLABS_API_KEY",
            "DEEPGRAM_API_KEY",
            "AWS_ACCESS_KEY_ID",
            "S3_BUCKET_URI",
        ),
    },
    "huggingface": {
        "label": "Hugging Face LibriSpeech dummy (bonafide)",
        "kind": "hf",
        "targets": ("librispeech-dummy",),
        "requires": ("AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "common-voice": {
        "label": "Hugging Face Common Voice Hindi (bonafide)",
        "kind": "hf",
        "targets": ("common-voice-hi",),
        "requires": ("HF_TOKEN", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "fleurs": {
        "label": "Hugging Face FLEURS Hindi (bonafide)",
        "kind": "hf",
        "targets": ("fleurs-hi",),
        "requires": ("HF_TOKEN", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "librispeech": {
        "label": "LibriSpeech clean (bonafide)",
        "kind": "hf",
        "targets": ("librispeech-clean",),
        "requires": ("HF_TOKEN", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "mls": {
        "label": "Multilingual LibriSpeech English (bonafide)",
        "kind": "hf",
        "targets": ("mls-en",),
        "requires": ("HF_TOKEN", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "voxceleb": {
        "label": "VoxCeleb1 (bonafide, HF stream)",
        "kind": "hf",
        "targets": ("voxceleb1",),
        "requires": ("HF_TOKEN", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "common-voice-en": {
        "label": "Mozilla Common Voice English (bonafide)",
        "kind": "hf",
        "targets": ("common-voice-en",),
        "requires": ("HF_TOKEN", "AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
    "ingest": {
        "label": "Consented ingest manifest (bonafide)",
        "kind": "ingest",
        "targets": ("ingest-manifest",),
        "requires": ("AWS_ACCESS_KEY_ID", "S3_BUCKET_URI", "INGEST_MANIFEST_CSV"),
    },
    "kokoro": {
        "label": "Kokoro-82M (local OSS API)",
        "kind": "tts",
        "targets": (("kokoro-82m", "kokoro"),),
        "requires": ("AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
        "hint": "Start first: python -m tts_servers.kokoro_server",
    },
    "bark": {
        "label": "Suno Bark",
        "kind": "tts",
        "targets": (("bark-oss", "bark"),),
        "requires": ("AWS_ACCESS_KEY_ID", "S3_BUCKET_URI"),
    },
}

# Registry source_id -> built-in SOURCES shortcut
SOURCE_ID_ALIASES: dict[str, str] = {
    "elevenlabs-v2": "elevenlabs",
    "deepgram-aura2": "deepgram",
    "librispeech-dummy": "huggingface",
    "common-voice-hi": "common-voice",
    "fleurs-hi": "fleurs",
    "librispeech-clean": "librispeech",
    "mls-en": "mls",
    "voxceleb1": "voxceleb",
    "ingest-manifest": "ingest",
    "kokoro-82m": "kokoro",
    "bark-oss": "bark",
}

_HTTP_TTS_HINT = (
    "openai_tts/kokoro adapters need a running HTTP TTS server "
    "(set OPENAI_TTS_API_URL, or start: python -m tts_servers.kokoro_server)"
)


def _profile_from_registry(source_id: str, db_path: str = reg.DB_PATH) -> dict:
    row = reg.get_source(source_id, db_path=db_path)
    if row is None:
        raise SystemExit(
            f"Unknown source {source_id!r}. Run: python -m pipeline sources"
        )

    adapter_key = row["adapter_key"]
    if adapter_key == "pending_adapter":
        raise SystemExit(
            f"Source {source_id!r} still has adapter_key=pending_adapter "
            f"(usually GitHub-only discovers). Approve with an adapter, e.g.:\n"
            f"  python -m pipeline approve {source_id} --adapter-key hf_tts\n"
            f"Or run by Hugging Face repo id so auto hf_tts can wire it."
        )

    label = row["name"] or source_id
    requires: tuple[str, ...] = ("AWS_ACCESS_KEY_ID", "S3_BUCKET_URI")

    if row["source_type"] == "real_corpus":
        requires = ("AWS_ACCESS_KEY_ID", "S3_BUCKET_URI")
        if row["adapter_key"] == "ingest_manifest":
            requires = requires + ("INGEST_MANIFEST_CSV",)
        elif row["adapter_key"] not in (
            "hf-internal-testing/librispeech_asr_dummy",
        ):
            requires = requires + ("HF_TOKEN",)
        kind = "ingest" if row["adapter_key"] == "ingest_manifest" else "hf"
        return {
            "label": label,
            "kind": kind,
            "targets": (source_id,),
            "requires": requires,
        }

    meta: dict = {
        "label": label,
        "kind": "tts",
        "targets": ((source_id, adapter_key),),
        "requires": requires,
    }
    if adapter_key in ("openai_tts", "kokoro"):
        meta["hint"] = _HTTP_TTS_HINT
    return meta


def resolve_profile(name: str, db_path: str = reg.DB_PATH) -> dict:
    """Resolve a CLI source name to a run profile.

    Accepts built-in SOURCES shortcuts, SOURCE_ID_ALIASES, registry source_ids,
    or Hugging Face repo names like ResembleAI/chatterbox.
    """
    if name in SOURCES:
        return SOURCES[name]
    if name in SOURCE_ID_ALIASES:
        return SOURCES[SOURCE_ID_ALIASES[name]]

    from discover_models import prepare_source_for_run

    source_id = prepare_source_for_run(name, auto_approve=True, db_path=db_path)
    return _profile_from_registry(source_id, db_path=db_path)


def list_sources() -> None:
    print("Available sources for `pipeline run <source>`:\n")
    print("Shortcuts:")
    width = max(len(k) for k in SOURCES)
    for key, meta in SOURCES.items():
        print(f"  {key:<{width}}  {meta['label']}")

    reg.init_db(reg.DB_PATH)
    seed_sources()
    shortcut_ids = set(SOURCE_ID_ALIASES)
    for meta in SOURCES.values():
        if meta["kind"] == "tts":
            shortcut_ids.update(sid for sid, _ in meta["targets"])
        else:
            shortcut_ids.update(meta["targets"])

    extra = [
        src
        for src in reg.list_sources(status="approved", data_class="synthetic", db_path=reg.DB_PATH)
        if src["adapter_key"] != "pending_adapter" and src["source_id"] not in shortcut_ids
    ]
    if extra:
        print("\nApproved registry TTS sources:")
        width2 = max(len(s["source_id"]) for s in extra)
        for src in extra:
            print(f"  {src['source_id']:<{width2}}  {src['name']}")

    print("\nExample:")
    print("  python -m pipeline run elevenlabs")
    print("  python -m pipeline run bark --samples 100")
    print("  python -m pipeline run deepgram --samples 100   # optional smaller batch")


def _require_env(keys: tuple[str, ...]) -> None:
    missing = [k for k in keys if not (os.getenv(k) or "").strip()]
    if missing:
        raise SystemExit("Missing required environment variables: " + ", ".join(missing))


def _keep_ids(meta: dict) -> set[str]:
    if meta["kind"] == "tts":
        return {sid for sid, _ in meta["targets"]}
    return set(meta["targets"])


def _own_prior_run_ids(label: str, db_path: str = reg.DB_PATH) -> set[str]:
    """Every pipeline_run_id this exact `pipeline run <source>` command has
    created in past invocations — plan_tts/plan_hf/plan_ingest all tag their
    reg.start_pipeline_run(triggered_by=...) with the distinctive prefix
    "pipeline run:{label}", so this query can never accidentally pick up a
    run_id belonging to a different process (jarvis_orchestrator.py, a
    concurrent `pipeline run` of a DIFFERENT source) sharing the same
    pipeline.db. Used to scope activate_only's cancellation to only this
    command's own stale leftovers — see activate_only's docstring for the
    real incident an unscoped call already caused once."""
    with reg.get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT run_id FROM pipeline_runs WHERE triggered_by LIKE ?",
            (f"pipeline run:{label}%",),
        ).fetchall()
    return {r["run_id"] for r in rows}


def activate_only(
    keep: set[str],
    db_path: str = reg.DB_PATH,
    *,
    only_run_ids: Optional[set[str]] = None,
) -> tuple[int, int]:
    """Approve `keep` sources, pause the rest, and cancel their stale pending
    work — but only work this same orchestrator invocation is responsible for.

    Without `only_run_ids`, the cancellation below matches *any* pending job
    for a non-kept source regardless of which pipeline_run planned it — which
    silently destroyed unrelated concurrent work (a separate targeted
    "boost" planning pass lost ~1,700 planned jobs to this exact mechanism
    the first time something else ran alongside the main orchestrator).
    Pass the calling orchestrator's own accumulated set of pipeline_run_ids
    to scope cancellation to only the stale leftovers from its own earlier
    cells, leaving anything planned by a different process alone.
    """
    paused = 0
    for src in reg.list_sources(db_path=db_path):
        sid = src["source_id"]
        if sid in keep:
            if src["status"] not in ("approved", "integrated"):
                reg.set_source_status(sid, "approved", db_path=db_path)
            continue
        if src["status"] in ("approved", "integrated"):
            reg.set_source_status(sid, "paused", db_path=db_path)
            paused += 1

    now = reg._now()
    placeholders = ",".join("?" * len(keep))
    params = [now, *keep]
    run_scope = ""
    if only_run_ids is not None:
        if not only_run_ids:
            return paused, 0
        run_placeholders = ",".join("?" * len(only_run_ids))
        run_scope = f" AND pipeline_run_id IN ({run_placeholders})"
        params.extend(only_run_ids)
    with reg.get_conn(db_path) as conn:
        cur = conn.execute(
            f"""
            UPDATE jobs SET status='cancelled', updated_at=?
            WHERE status IN ('pending','claimed','running')
              AND source_id NOT IN ({placeholders}){run_scope}
            """,
            params,
        )
        cancelled = cur.rowcount
    return paused, cancelled


def plan_tts(
    meta: dict,
    n: int,
    *,
    dataset_variant: str = "normal",
    share_mode: str = "shared",
    share_ratio: float = 0.5,
    hybrid_ratio: float = 0.5,
    languages: Optional[Sequence[str]] = None,
    db_path: str = reg.DB_PATH,
) -> str:
    source_ids = [sid for sid, _ in meta["targets"]]
    langs = parse_languages(languages)
    pool_need = pool_size_for_allocation(
        n, len(source_ids), share_mode=share_mode, share_ratio=share_ratio
    )
    seed_n = max(pool_need, 50)

    if dataset_variant == "near_silent":
        seed_bulk_transcripts(n=seed_n, utterance_kind="near_silent", db_path=db_path)
    elif dataset_variant == "hybrid":
        ratio = max(0.0, min(1.0, float(hybrid_ratio)))
        n_silent = int(round(seed_n * ratio))
        n_normal = seed_n - n_silent
        lang_quotas = balance_plan(n_normal, langs)
        for lang, quota in lang_quotas.items():
            if quota > 0:
                seed_bulk_transcripts(
                    n=quota, utterance_kind="normal", language_code=lang, db_path=db_path
                )
        seed_bulk_transcripts(n=max(n_silent, 1), utterance_kind="near_silent", db_path=db_path)
    else:
        lang_quotas = balance_plan(seed_n, langs)
        for lang, quota in lang_quotas.items():
            if quota > 0:
                seed_bulk_transcripts(
                    n=quota, utterance_kind="normal", language_code=lang, db_path=db_path
                )

    pool = select_transcript_pool(
        pool_need,
        dataset_variant=dataset_variant,
        hybrid_ratio=hybrid_ratio,
        languages=langs,
        db_path=db_path,
    )
    allocation = allocate_transcripts_for_sources(
        pool,
        source_ids,
        share_mode=share_mode,
        share_ratio=share_ratio,
        n_per_source=n,
    )

    run_id = reg.start_pipeline_run(triggered_by=f"pipeline run:{meta['label']}")
    created = 0
    for source_id, adapter_key in meta["targets"]:
        txn_ids = allocation[source_id]
        female, male = n // 2, n - n // 2
        if adapter_key in GENDER_NEUTRAL_MODELS:
            female, male = n, 0
        try:
            voice_reg, voice_plan = resolve_voices(adapter_key, female, male, api_key=None)
        except ValueError:
            voice_reg = {
                "default": {
                    "name": "default",
                    "el_voice_id": "default",
                    "voice_type": -1,
                    "accent": "unknown",
                }
            }
            voice_plan = [("default", n)]
        pairs = assign_voices_to_transcripts(txn_ids, voice_plan)
        for transcript_id, voice_name in pairs:
            transcript_row = reg.get_transcript(transcript_id, db_path=db_path)
            vinfo = voice_reg.get(voice_name, {})
            lang_label = (
                (transcript_row["language_code"] if transcript_row else None)
                or langs[0]
            )
            config = {
                "language_label": lang_label,
                "bulk_demo": True,
                "el_voice_id": vinfo.get("el_voice_id"),
                "voice_type": vinfo.get("voice_type"),
                "accent": vinfo.get("accent", "unknown"),
                **planning_tags(
                    dataset_variant=dataset_variant,
                    share_mode=share_mode,
                    share_ratio=share_ratio,
                    hybrid_ratio=hybrid_ratio,
                    language_label=lang_label,
                    transcript_row=transcript_row,
                ),
                # Set here, after the planning_tags() spread, specifically so
                # nothing in that shared dict can ever clobber it (see
                # planning_tags' own docstring for why that's not a
                # theoretical concern) -- without this, registry.list_samples's
                # dataset_version filter (used by manifest.build_manifests,
                # which every `pipeline run <source>` invocation calls at the
                # end) finds no match, and this command's own samples are
                # silently excluded from its own train/val/test manifests.
                "dataset_version": s3w.DATASET_VERSION,
                "base_dataset_version": s3w.DATASET_VERSION,
            }
            if adapter_key == "elevenlabs":
                config["model_variant"] = "eleven_multilingual_v2"
            reg.create_job(
                source_id=source_id,
                transcript_id=transcript_id,
                voice_id=voice_name,
                generation_config=config,
                pipeline_run_id=run_id,
                db_path=db_path,
            )
            created += 1
    print(f"Planned {created} TTS job(s)  run_id={run_id}")
    return run_id


def _hf_stream_config(source_id: str) -> dict:
    configs = {
        "common-voice-hi": {
            "hf_config": "hi",
            "hf_split": "train",
            "text_column": "sentence",
            "language_label": "hi",
            "language": "Hindi",
        },
        "common-voice-en": {
            "hf_config": "en",
            "hf_split": "train",
            "text_column": "sentence",
            "language_label": "en",
            "language": "English",
        },
        "fleurs-hi": {
            "hf_config": "hi_in",
            "hf_split": "train",
            "text_column": "transcription",
            "language_label": "hi",
            "language": "Hindi",
        },
        "fleurs-en": {
            "hf_config": "en_us",
            "hf_split": "train",
            "text_column": "transcription",
            "language_label": "en",
            "language": "English",
        },
        "librispeech-clean": {
            "hf_config": "clean",
            "hf_split": "validation",
            "text_column": "text",
            "language_label": "en",
            "language": "English",
            "hf_dataset": "openslr/librispeech_asr",
        },
        "mls-en": {
            "hf_config": "english",
            "hf_split": "train",
            "text_column": "text",
            "language_label": "en",
            "language": "English",
            "hf_dataset": "facebook/multilingual_librispeech",
        },
        "voxceleb1": {
            "hf_config": None,
            "hf_split": "train",
            "text_column": "text",
            "language_label": "en",
            "language": "English",
            "hf_dataset": "ProgramComputer/voxceleb",
            "trust_remote_code": True,
        },
    }
    if source_id in configs:
        return configs[source_id]
    return {
        "hf_config": "clean",
        "hf_split": "validation",
        "text_column": "text",
        "language_label": "en",
        "language": "English",
    }


def plan_hf(
    meta: dict,
    n: int,
    *,
    languages: Optional[Sequence[str]] = None,
    db_path: str = reg.DB_PATH,
) -> str:
    langs = parse_languages(languages)
    run_id = reg.start_pipeline_run(triggered_by=f"pipeline run:{meta['label']}")
    created = 0
    for source_id in meta["targets"]:
        cfg = _hf_stream_config(source_id)
        lang_quotas = balance_plan(n, langs)
        stream_index = 0
        for lang, quota in lang_quotas.items():
            if quota <= 0:
                continue
            job_cfg = dict(cfg)
            if lang != cfg.get("language_label"):
                job_cfg["language_label"] = lang
                job_cfg["language"] = lang
            for _ in range(quota):
                placeholder_id = reg.add_transcript(
                    transcript_id=f"txn_run_hf_{source_id}_{stream_index}",
                    text="(streamed - pending)",
                    language=job_cfg["language"],
                    language_code=job_cfg["language_label"],
                    domain="real_corpus_stream",
                    gen_model="n/a",
                    db_path=db_path,
                )
                reg.create_job(
                    source_id=source_id,
                    transcript_id=placeholder_id,
                    voice_id=None,
                    generation_config={
                        "hf_config": job_cfg.get("hf_config"),
                        "hf_split": job_cfg["hf_split"],
                        "text_column": job_cfg["text_column"],
                        "language_label": job_cfg["language_label"],
                        "hf_dataset": job_cfg.get("hf_dataset"),
                        "trust_remote_code": job_cfg.get("trust_remote_code", False),
                        "stream_index": stream_index,
                        "dataset_variant": "real",
                        "utterance_kind": "normal",
                        # Without these, registry.list_samples's dataset_version
                        # filter (used by manifest.build_manifests, which every
                        # `pipeline run <source>` invocation calls at the end)
                        # finds no match via json_extract and silently excludes
                        # every sample this command ever produces from its own
                        # train/val/test manifests.
                        "dataset_version": s3w.DATASET_VERSION,
                        "base_dataset_version": s3w.DATASET_VERSION,
                    },
                    pipeline_run_id=run_id,
                    db_path=db_path,
                )
                created += 1
                stream_index += 1
    print(f"Planned {created} Hugging Face stream job(s)  run_id={run_id}")
    return run_id


def plan_ingest(meta: dict, n: int, db_path: str = reg.DB_PATH) -> str:
    from real_ingest_adapter import _load_manifest

    manifest = os.getenv("INGEST_MANIFEST_CSV", "").strip()
    if not manifest:
        raise SystemExit("Set INGEST_MANIFEST_CSV to a consented clip manifest CSV.")
    rows = _load_manifest(manifest)
    if not rows:
        raise SystemExit(f"No consented rows in {manifest}")

    run_id = reg.start_pipeline_run(triggered_by=f"pipeline run:{meta['label']}")
    created = 0
    for source_id in meta["targets"]:
        for i in range(min(n, len(rows))):
            row = rows[i]
            placeholder_id = reg.add_transcript(
                transcript_id=f"txn_ingest_{source_id}_{i}",
                text=row.get("transcript") or "(ingested clip)",
                language=row.get("language") or "English",
                language_code=row.get("language") or "en",
                domain="ingest_manifest",
                gen_model="n/a",
                db_path=db_path,
            )
            reg.create_job(
                source_id=source_id,
                transcript_id=placeholder_id,
                voice_id=None,
                generation_config={
                    "manifest_path": manifest,
                    "stream_index": i,
                    "language_label": row.get("language") or "en",
                    "dataset_variant": "real",
                    "utterance_kind": "normal",
                    "channel_type": row.get("channel_type") or "unknown",
                    "consent_id": row.get("consent_id"),
                    # See the matching comment in plan_hf above.
                    "dataset_version": s3w.DATASET_VERSION,
                    "base_dataset_version": s3w.DATASET_VERSION,
                },
                pipeline_run_id=run_id,
                db_path=db_path,
            )
            created += 1
    print(f"Planned {created} ingest job(s)  run_id={run_id}")
    return run_id


def run_source(
    name: str,
    *,
    samples: int = 1000,
    worker_id: Optional[str] = None,
    plan_only: bool = False,
    skip_manifest: bool = False,
    dataset_variant: str = "normal",
    share_mode: str = "shared",
    share_ratio: float = 0.5,
    hybrid_ratio: float = 0.5,
    languages: Optional[Sequence[str] | str] = None,
    split_strategy: str = "both",
) -> None:
    reg.init_db(reg.DB_PATH)
    seed_sources()
    meta = resolve_profile(name)
    _require_env(meta["requires"])
    if meta.get("hint"):
        print(f"Note: {meta['hint']}")

    langs = parse_languages(languages)
    print(f"Source: {meta['label']}")
    print(f"Samples per target: {samples}")
    if meta["kind"] == "tts":
        print(
            f"Dataset variant: {dataset_variant}  share_mode: {share_mode}  "
            f"share_ratio: {share_ratio}  hybrid_ratio: {hybrid_ratio}  "
            f"languages: {','.join(langs)}"
        )
    else:
        print(f"Languages: {','.join(langs)}")
    keep = _keep_ids(meta)
    # Scoped to only THIS command's own past invocations (see
    # _own_prior_run_ids/activate_only docstrings) — an unscoped call matches
    # any pending job for a non-kept source regardless of which pipeline_run
    # planned it, which already destroyed ~1,700 unrelated jobs from a
    # concurrent process once.
    paused, cancelled = activate_only(keep, only_run_ids=_own_prior_run_ids(meta["label"]))
    # Deliberately NOT calling reg.reset_stale_running(stale_after_seconds=0)
    # here: run_worker (called a few lines below, in this same function) already
    # does that recovery itself with the standard 900s threshold. A 0-second,
    # unscoped call here would immediately resurrect every 'claimed'/'running'
    # job pipeline-wide, including ones a genuinely-still-running worker from a
    # concurrent invocation is actively holding — not just this command's own
    # stale leftovers.
    print(f"Activated {len(keep)} source(s); paused={paused} cancelled_other={cancelled}")

    # Explicitly re-running a source is the human decision to retry: give its
    # previously quarantined jobs another chance (job ids are deterministic, so
    # without this a re-run plans "new" jobs that are silently skipped).
    requeued = sum(reg.requeue_quarantined(sid) for sid in keep)
    if requeued:
        print(f"Re-queued {requeued} previously quarantined job(s) for retry")

    if meta["kind"] == "tts":
        plan_tts(
            meta,
            samples,
            dataset_variant=dataset_variant,
            share_mode=share_mode,
            share_ratio=share_ratio,
            hybrid_ratio=hybrid_ratio,
            languages=langs,
        )
    elif meta["kind"] == "ingest":
        plan_ingest(meta, samples)
    else:
        plan_hf(meta, samples, languages=langs)

    print("Job status:", reg.job_status_counts())
    if plan_only:
        print("Plan only - worker not started.")
        return

    wid = worker_id or f"{name}-w1"
    print(f"Worker: {wid} (draining full queue)")
    # No max_jobs cap - process every pending/claimable job until the queue is empty.
    run_worker(wid, max_jobs=None)

    print("Rebuilding master_meta_data.csv for this run's providers...")
    from master_metadata import rebuild_for_source_ids

    rebuild_for_source_ids(sorted(keep))

    if not skip_manifest:
        print("Building manifests...")
        from eval_report import build_eval_report

        summary = build_manifests(split_strategy=split_strategy)  # type: ignore[arg-type]
        report = build_eval_report()
        print(
            f"Manifests ready - duration_sec={summary.get('total_duration_sec', '?')} "
            f"eval_report={report.get('json_path')}"
        )

    print("Done.")
