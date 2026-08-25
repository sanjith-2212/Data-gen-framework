"""One-command Jarvis dataset automation with local launcher and remote execution modes."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import registry as reg
import s3_writer as s3w
import transcript_planning as tp
from allocation_planning import hierarchical_budget
from balance_planning import parse_languages
from discover_models import prepare_source_for_run, run_discovery
from jarvis_client import JarvisClient
from pipeline.runners import activate_only
from plan_from_transcripts import DEFAULT_PROMPT_VERSIONS, plan_from_transcripts
from seed_registry import seed_sources
from transcript_gen import run_curriculum

REPO_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DEFAULT = REPO_ROOT / "manifests" / "orchestrator_checkpoint.json"
DEFAULT_TYPES = ("normal", "noise", "mixed", "single")
DEFAULT_SHARE_MODE = "shared"
TYPE_TO_VARIANT = {
    "normal": "normal",
    "noise": "near_silent",
    "mixed": "hybrid",
    "single": "single",
}
CURRICULUM_BY_VARIANT = {
    "near_silent": [REPO_ROOT / "curriculum" / "near_silent_nonlexical_long.json"],
    "normal": [REPO_ROOT / "curriculum" / "normal_multilang_bank_support_long.json"],
    "hybrid": [
        REPO_ROOT / "curriculum" / "near_silent_nonlexical_long.json",
        REPO_ROOT / "curriculum" / "normal_multilang_bank_support_long.json",
    ],
}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value).strip("_")


def _load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _count_transcripts(*, language_code: str, utterance_kind: str, db_path: str) -> int:
    # Must filter by the same prompt_version allow-list select_transcript_pool()
    # uses at planning time — otherwise stale rows from earlier prompt-template
    # iterations (e.g. old datasetversion_smoke* runs) satisfy this "do we have
    # enough" check while being invisible to the real selection query, silently
    # skipping the fresh generation that's actually needed.
    placeholders = ",".join("?" * len(DEFAULT_PROMPT_VERSIONS))
    with reg.get_conn(db_path) as conn:
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS n
            FROM transcripts
            WHERE language_code=? AND utterance_kind=? AND prompt_version IN ({placeholders})
            """,
            (language_code, utterance_kind, *DEFAULT_PROMPT_VERSIONS),
        ).fetchone()
    return int(row["n"] if row else 0)


def _language_display_name(template_path: Path, language_code: str) -> str:
    payload = json.loads(template_path.read_text(encoding="utf-8"))
    for batch in payload["batches"]:
        if str(batch.get("language_code", "")).lower() == language_code.lower():
            return batch.get("language") or language_code
    return language_code


def _translate_missing_concepts(
    *, language: str, language_code: str, need: int, db_path: str
) -> int:
    """Cover a 'normal' transcript shortfall by translating existing concepts
    from other languages, before any brand-new LLM generation happens.

    Thin wrapper: the actual gap-finding + translation lives in
    transcript_translate.find_and_translate_missing_concepts, shared with
    translation_worker.py's continuous background pass so both can never
    drift out of sync on what "missing" means. This wrapper exists only so
    the per-cell generation loop's call site reads naturally (a shortfall of
    `need` rows to cover), not because the logic itself is different here.
    """
    if need <= 0:
        return 0
    from transcript_translate import find_and_translate_missing_concepts

    return find_and_translate_missing_concepts(language, language_code, need, db_path=db_path)


def _scaled_batches(template_path: Path, *, language_code: str, total_n: int) -> dict:
    payload = json.loads(template_path.read_text(encoding="utf-8"))
    chosen = [
        batch
        for batch in payload["batches"]
        if str(batch.get("language_code", "")).lower() == language_code.lower()
    ]
    if not chosen:
        raise RuntimeError(f"no curriculum batches for language={language_code} in {template_path.name}")
    base_total = sum(int(batch.get("n", 0)) for batch in chosen)
    if base_total <= 0:
        raise RuntimeError(f"curriculum {template_path.name} has no positive batch counts for {language_code}")
    ratio = float(total_n) / float(base_total)
    scaled = []
    assigned = 0
    for idx, batch in enumerate(chosen):
        copy = dict(batch)
        if idx == len(chosen) - 1:
            copy["n"] = max(1, total_n - assigned)
        else:
            copy["n"] = max(1, int(round(int(batch["n"]) * ratio)))
            assigned += copy["n"]
        scaled.append(copy)
    return {"description": payload.get("description", ""), "batches": scaled}


def _generate_transcripts_until_ready(
    *,
    dataset_variant: str,
    language_code: str,
    pool_need: int,
    hybrid_ratio: float,
    db_path: str,
) -> dict:
    targets: dict[str, int] = {}
    if dataset_variant == "normal":
        targets["normal"] = max(pool_need + 20, int(math.ceil(pool_need * 1.1)))
    elif dataset_variant == "near_silent":
        targets["near_silent"] = max(pool_need + 20, int(math.ceil(pool_need * 1.1)))
    elif dataset_variant == "single":
        targets["single"] = max(pool_need + 20, int(math.ceil(pool_need * 1.1)))
    else:
        silent_need = int(math.ceil(pool_need * max(0.0, min(1.0, hybrid_ratio))))
        normal_need = max(0, pool_need - silent_need)
        targets["normal"] = max(normal_need + 20, int(math.ceil(normal_need * 1.15)))
        targets["near_silent"] = max(silent_need + 20, int(math.ceil(silent_need * 1.15)))

    counts = {
        "normal": _count_transcripts(language_code=language_code, utterance_kind="normal", db_path=db_path),
        "near_silent": _count_transcripts(
            language_code=language_code,
            utterance_kind="near_silent",
            db_path=db_path,
        ),
        "single": _count_transcripts(
            language_code=language_code,
            utterance_kind="single",
            db_path=db_path,
        ),
    }
    if "single" in targets and counts["single"] < targets["single"]:
        from bulk_seed_transcripts import seed_bulk_transcripts

        seed_bulk_transcripts(
            targets["single"] - counts["single"] + 20,
            utterance_kind="single",
            language_code=language_code,
            db_path=db_path,
        )
        counts["single"] = _count_transcripts(
            language_code=language_code,
            utterance_kind="single",
            db_path=db_path,
        )
    for _ in range(3):
        progressed = False
        for template_path in CURRICULUM_BY_VARIANT.get(dataset_variant, []):
            utterance_kind = "near_silent" if "near_silent" in template_path.name else "normal"
            missing = max(0, targets.get(utterance_kind, 0) - counts.get(utterance_kind, 0))
            if missing <= 0:
                continue
            if utterance_kind == "normal":
                # Prefer backfilling an existing concept (a natural translation
                # of whichever language minted it first) over minting brand-new
                # content — see _translate_missing_concepts / transcript_translate.py.
                # Only the shortfall this doesn't cover falls through to the
                # unchanged run_curriculum path below, which itself mints fresh
                # concept_ids other languages can later translate from.
                translated = _translate_missing_concepts(
                    language=_language_display_name(template_path, language_code),
                    language_code=language_code,
                    need=missing,
                    db_path=db_path,
                )
                if translated:
                    counts[utterance_kind] = _count_transcripts(
                        language_code=language_code,
                        utterance_kind=utterance_kind,
                        db_path=db_path,
                    )
                    missing = max(0, targets.get(utterance_kind, 0) - counts.get(utterance_kind, 0))
                    progressed = True
                if missing <= 0:
                    continue
            scaled = _scaled_batches(
                template_path,
                language_code=language_code,
                total_n=max(missing, 50),
            )
            with tempfile.NamedTemporaryFile(
                "w",
                suffix=f"_{language_code}_{template_path.name}",
                delete=False,
                encoding="utf-8",
            ) as handle:
                json.dump(scaled, handle, indent=2, ensure_ascii=False)
                temp_path = Path(handle.name)
            try:
                run_curriculum(str(temp_path), dry_run=False, db_path=db_path)
            finally:
                temp_path.unlink(missing_ok=True)
            counts[utterance_kind] = _count_transcripts(
                language_code=language_code,
                utterance_kind=utterance_kind,
                db_path=db_path,
            )
            progressed = True
        if not progressed or all(counts[k] >= targets.get(k, 0) for k in targets):
            break
    return counts


def _subprocess_env(dataset_version: str) -> dict:
    env = os.environ.copy()
    env["DATASET_VERSION"] = dataset_version
    # Do NOT hardcode a MIN_DURATION_SEC default here — validator.py already has
    # sensible per-utterance-kind floors (0.3s normal / 0.2s single / 1.0s
    # near_silent). A blanket "5" default used to be forced onto every worker
    # subprocess here, overriding the normal-kind floor and quarantining
    # perfectly valid ~4.5-4.9s sentences as "too short" — driving real
    # sources into circuit-breaker pauses over a validation bug, not an actual
    # model problem. `env` already inherits any real override the caller's own
    # environment sets, via the `os.environ.copy()` above; nothing forces one.
    # Do NOT force S3_MODEL_PARTITION_MODE=adapter_only here: the generic hf_tts
    # adapter now self-partitions by real Hub repo id (see s3_writer.model_partition),
    # so forcing adapter_only would collapse every distinct HF model back into a
    # single model=hf_tts/ folder per provider.
    env.setdefault("S3_LAYOUT", "hierarchical")
    env.setdefault("PURGE_MODEL_CACHE", "1")
    # This VM's CPU (AMD EPYC 9554, AVX-512-VNNI/BF16) triggers a real oneDNN
    # codegen bug in libtorch_cpu.so on certain ops — a hardware "trap divide
    # error" (SIGFPE) that kills the process outright, confirmed via dmesg
    # kernel traps correlating with several "recipe process died during synth"
    # failures. Capping oneDNN's ISA selection to AVX2 is the standard,
    # documented mitigation; it costs some CPU-fallback perf, not correctness.
    env.setdefault("DNNL_MAX_CPU_ISA", "AVX2")
    env.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
    return env


def _run_subprocess(args: list[str], *, env: Optional[dict] = None) -> None:
    subprocess.run(args, cwd=str(REPO_ROOT), env=env, check=True)


def _run_subprocess_pool(jobs: list[tuple[list[str], dict]]) -> None:
    """Launch len(jobs) worker subprocesses concurrently and wait for all of
    them, raising if any exits non-zero — the N-worker analog of
    _run_subprocess's single blocking call+check=True. Cell sequencing and
    checkpoint bookkeeping stay exactly as they are; only the worker-launch
    step within one cell becomes parallel. claim_next_job's own
    --pipeline-run-id-scoped atomic UPDATE...RETURNING already partitions
    work safely across however many of these run concurrently — no manual
    sharding needed here.
    """
    procs = [
        subprocess.Popen(args, cwd=str(REPO_ROOT), env=env) for args, env in jobs
    ]
    failures = []
    for (args, _env), proc in zip(jobs, procs):
        code = proc.wait()
        if code != 0:
            failures.append((args, code))
    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(procs)} pooled worker subprocess(es) failed: {failures}"
        )


def _group_sources_by_provider(source_ids: list[str], db_path: str) -> dict[str, list[str]]:
    """C — groups cell_sources by provider (falling back to adapter_key when a
    source has no provider set), same fallback convention as
    master_metadata.py::rebuild_provider_scan. Only meaningful for
    dataset_type='mixed' cells: within one provider's group of models, C forces
    share_mode='shared' so every model in the group synthesizes the identical
    transcript set (clean cross-model comparison within a provider); different
    groups draw different transcript chunks from each other (see
    plan_from_transcripts's pool_offset param) so two providers' groups don't
    just duplicate the exact same top-N sentences again.

    Preserves cell_sources' relative order within and across groups (dict
    insertion order), so which provider group runs first is deterministic run
    to run.
    """
    groups: dict[str, list[str]] = {}
    for sid in source_ids:
        row = reg.get_source(sid, db_path=db_path)
        key = (row["provider"] if row and row["provider"] else None) or (row["adapter_key"] if row else sid)
        groups.setdefault(key, []).append(sid)
    return groups


def _launch_workers_for_run(
    run_id: str,
    *,
    dataset_type: str,
    language_code: str,
    args: argparse.Namespace,
    worker_id_suffix: str = "",
) -> None:
    """Launch this cell's (or, for a mixed cell, this provider-group's) worker
    pool against one run_id and block until all workers exit. Pulled out of
    the cell loop so C (provider-scoped mixed-cell planning) can call it once
    per provider-group's own run_id instead of duplicating the whole
    single/multi-worker launch block.
    """
    workers_per_cell = max(1, args.workers_per_cell)
    if workers_per_cell == 1:
        env = _subprocess_env(args.dataset_version)
        worker_id = f"{args.worker_id_prefix}-{_safe_slug(dataset_type)}-{language_code}{worker_id_suffix}"
        _run_subprocess(
            [
                sys.executable, "-m", "pipeline", "worker",
                "--worker-id", worker_id,
                "--pipeline-run-id", run_id,
            ],
            env=env,
        )
        return
    # >1 concurrent worker per cell used to force PURGE_MODEL_CACHE=0
    # fleet-wide here, because worker.py::_maybe_purge_source_cache could
    # delete a sibling worker's on-disk model/venv cache out from under it
    # mid-use. Left disabled for an entire multi-worker session, that leak is
    # exactly what filled 468GB on VM-1 with dead weight from models tried
    # once and never cleaned up. The actual race is now closed at the source
    # (registry.count_source_inflight_jobs_in_run — a 'claimed'/'running' job
    # for a source always blocks its purge, independent of whether the source
    # is still claimable), so this override is no longer needed; the default
    # (enabled) from _subprocess_env applies. Each worker is still pinned to
    # one physical GPU via CUDA_VISIBLE_DEVICES, round-robined across
    # --gpu-count — hf_tts_solver.py::_pick_device() hardcodes "cuda:0", so
    # without this every worker on a multi-GPU box would silently pile onto
    # GPU 0.
    pool_jobs = []
    for i in range(workers_per_cell):
        env = _subprocess_env(args.dataset_version)
        env["CUDA_VISIBLE_DEVICES"] = str(i % max(1, args.gpu_count))
        worker_id = (
            f"{args.worker_id_prefix}-{_safe_slug(dataset_type)}-"
            f"{language_code}{worker_id_suffix}-w{i}"
        )
        pool_jobs.append((
            [
                sys.executable, "-m", "pipeline", "worker",
                "--worker-id", worker_id,
                "--pipeline-run-id", run_id,
            ],
            env,
        ))
    _run_subprocess_pool(pool_jobs)


# Hub repos that are poor fits for unattended Jarvis automation (GGUF, heavy git
# installs, voice-clone stacks, realtime stacks, etc.).
# Model-selection logic (which candidates are usable, and how they rank for a
# given language) lives in model_selection.py now — see that module's
# docstring for why the extraction is safe (the caches below are private to
# those functions; this file only ever calls in via plain arguments).
from model_selection import (  # noqa: E402
    DEAD_SOURCES_FILE,
    _adapter_rank,
    _all_languages_have_enough,
    _denylisted_sources,
    _hub_repo_key,
    _is_hf_hub_source,
    _is_proven_dead,
    _is_unsuitable_hf_model,
    _MMS_LANG_SUFFIX,
    _pick_sources_for_language,
    _SELF_HOSTED_ADAPTERS,
    _skip_for_remote,
    _skip_for_remote_reason,
    _update_session_excluded,
)


def _pause_unsuitable_hf_sources(db_path: str) -> int:
    paused = 0
    for row in reg.list_sources(db_path=db_path):
        if not _is_hf_hub_source(row):
            continue
        reason = _skip_for_remote_reason(row)
        if reason is None:
            continue
        if row["status"] in ("paused", "deprecated", "failed"):
            continue
        reg.set_source_status(row["source_id"], "paused", reason=reason, db_path=db_path)
        paused += 1
    return paused


def _prune_selected_sources(source_ids: list[str], db_path: str) -> list[str]:
    kept: list[str] = []
    for sid in source_ids:
        row = reg.get_source(sid, db_path=db_path)
        reason = _skip_for_remote_reason(row) if row is not None else "unknown_source_id"
        if row is None or reason is not None:
            label = (row["name"] if row else None) or sid
            print(f"  [pruned bad model] {sid} ({label})")
            if row and row["status"] not in ("paused", "deprecated", "failed"):
                reg.set_source_status(sid, "paused", reason=reason, db_path=db_path)
            continue
        kept.append(sid)
    return kept


def _iter_hf_tts_sources(db_path: str) -> list[str]:
    ranked: list[tuple[tuple[int, str], str]] = []
    for row in reg.list_sources(db_path=db_path):
        if row["source_type"] not in ("tts", "tts_model"):
            continue
        if not _is_hf_hub_source(row):
            continue
        if _skip_for_remote(row):
            continue
        source_url = str(row["source_url"] or "")
        source_name = str(row["name"] or "")
        adapter_key = str(row["adapter_key"] or "")
        # Many Hub repos auto-wire to kokoro/bark/chatterbox adapters instead of staying hf_tts.
        if (
            adapter_key != "pending_adapter"
            and (
                adapter_key in _SELF_HOSTED_ADAPTERS
                or "huggingface.co" in source_url
                or "/" in source_name
            )
        ):
            ranked.append(
                (
                    (_adapter_rank(adapter_key, source_name), source_name.lower()),
                    row["source_id"],
                )
            )
    seen: set[str] = set()
    ordered: list[str] = []
    for _priority, source_id in sorted(ranked):
        if source_id not in seen:
            seen.add(source_id)
            ordered.append(source_id)
    return ordered


_SELECTION_VERSION = "auto_score_v1"


def _auto_seed_mms_for_languages(
    candidates: list[str],
    seen_repos: set[str],
    seen_attempts: set[str],
    languages: list[str],
    db_path: str,
) -> None:
    """Try facebook/mms-tts-{locale} repos derived from language codes — no manual list."""
    tried: set[str] = set()
    for lang in languages:
        for suffix, code in _MMS_LANG_SUFFIX.items():
            if code != lang:
                continue
            repo = f"facebook/mms-tts-{suffix}"
            if repo in tried:
                continue
            tried.add(repo)
            try:
                approved_sid = prepare_source_for_run(repo, auto_approve=True, db_path=db_path)
            except SystemExit as exc:
                print(f"  [auto-seed skip] {repo}: {exc}")
                continue
            seen_attempts.add(approved_sid)
            post = reg.get_source(approved_sid, db_path=db_path)
            if post is None:
                continue
            repo_key = _hub_repo_key(post)
            if repo_key in seen_repos:
                continue
            candidates.insert(0, approved_sid)
            seen_repos.add(repo_key)
            print(f"  [auto-seed mms {lang}] {approved_sid}")


def discover_runnable_sources(
    *,
    target_count: int,
    start_limit: int,
    limit_step: int,
    max_limit: int,
    db_path: str,
    languages: list[str],
    seed: Optional[list[str]] = None,
) -> tuple[list[str], list[str]]:
    candidates: list[str] = []
    seen_attempts: set[str] = set()
    seen_repos: set[str] = set()
    for sid in seed or []:
        row = reg.get_source(sid, db_path=db_path)
        if row is None or _skip_for_remote(row):
            continue
        if sid in seen_attempts:
            continue
        seen_attempts.add(sid)
        repo_key = _hub_repo_key(row)
        if repo_key in seen_repos:
            continue
        candidates.append(sid)
        seen_repos.add(repo_key)
    _auto_seed_mms_for_languages(candidates, seen_repos, seen_attempts, languages, db_path)
    scanned_limit = start_limit
    while scanned_limit <= max_limit:
        print(f"[jarvis] discovery pass limit={scanned_limit}")
        run_discovery(limit=scanned_limit, db_path=db_path)
        _auto_seed_mms_for_languages(candidates, seen_repos, seen_attempts, languages, db_path)
        for sid in _iter_hf_tts_sources(db_path):
            if sid in seen_attempts:
                continue
            row = reg.get_source(sid, db_path=db_path)
            if row is None:
                continue
            seen_attempts.add(sid)
            ref = row["name"] or sid
            try:
                approved_sid = prepare_source_for_run(ref, auto_approve=True, db_path=db_path)
            except SystemExit as exc:
                print(f"  [skip] {sid}: {exc}")
                continue
            post = reg.get_source(approved_sid, db_path=db_path)
            if post and post["status"] in ("approved", "integrated"):
                repo_key = _hub_repo_key(post)
                if repo_key in seen_repos:
                    print(f"  [skip duplicate repo] {approved_sid} ({repo_key})")
                    continue
                candidates.append(approved_sid)
                seen_repos.add(repo_key)
                print(f"  [candidate {len(candidates)}] {approved_sid}")
        if _all_languages_have_enough(candidates, languages, target_count, db_path):
            print(f"[jarvis] all languages have {target_count} model picks")
            break
        scanned_limit += limit_step
    print(f"[jarvis] discovered {len(candidates)} approved candidate(s)")
    for lang in languages:
        n = len(
            _pick_sources_for_language(candidates, lang, target_count, db_path, quiet=True)
        )
        print(f"[jarvis] language={lang}: {n}/{target_count} models")
        if n < target_count:
            print(
                f"  [warn] language={lang} below target — cell will run with {n} models"
            )
    union: list[str] = []
    seen_union: set[str] = set()
    for lang in languages:
        picks = _pick_sources_for_language(candidates, lang, target_count, db_path)
        for sid in picks:
            if sid not in seen_union:
                union.append(sid)
                seen_union.add(sid)
    print(f"[jarvis] union of per-language picks: {len(union)} unique model(s)")
    if not union:
        raise RuntimeError(
            f"no runnable Hugging Face TTS models for languages {','.join(languages)}"
        )
    return candidates, union


def _parse_types(raw: str) -> list[str]:
    types = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not types:
        return list(DEFAULT_TYPES)
    allowed = set(DEFAULT_TYPES)
    bad = [value for value in types if value not in allowed]
    if bad:
        raise ValueError(f"unknown types: {', '.join(bad)} (expected {', '.join(DEFAULT_TYPES)})")
    return types


def _variant_for_type(dataset_type: str) -> str:
    key = (dataset_type or "normal").strip().lower()
    if key not in TYPE_TO_VARIANT:
        raise ValueError(f"unknown dataset type: {key!r}")
    return TYPE_TO_VARIANT[key]


def _checkpoint_template(args: argparse.Namespace) -> dict:
    return {
        "started_at": _now(),
        "base_dataset_version": args.dataset_version,
        "samples_per_model": args.samples_per_model,
        "target_models": args.model_count,
        "languages": parse_languages(args.languages),
        "types": _parse_types(args.types),
        "cells": {},
        "selected_sources": [],
        "candidate_sources": [],
        "selection_version": _SELECTION_VERSION,
        "completed_type_language": [],
        "remote_mode": True,
        "s3_layout": "hierarchical",
    }


def _checkpoint_s3_key(dataset_version: str, tag: str = "") -> str:
    # tag distinguishes one machine's checkpoint from another's when several
    # VMs share the same --dataset-version (so their actual sample data lands
    # in the same S3 prefix) but must not stomp each other's checkpoint file.
    # Deliberately NOT folded into dataset_version itself: that field also
    # drives the real raw/standardized data path (via base_dataset_version in
    # generation_config), so changing it per machine would split the data
    # into separate folders instead of merging it.
    #
    # Falls back to s3_writer.machine_tag() (hostname-based) when no explicit
    # --checkpoint-tag/CHECKPOINT_TAG was given, rather than an empty tag —
    # relying on every operator remembering to set a distinct tag per machine
    # is exactly the kind of convention that silently breaks: two machines
    # both left untagged would read/write the identical S3 key with no merge
    # and no last-writer-wins warning, each blind to the other's cells,
    # potentially reporting a cell "completed" that this machine never
    # actually generated a single sample for.
    effective_tag = tag or s3w.machine_tag()
    filename = f"jarvis_checkpoint_{effective_tag}.json"
    return s3w.checkpoint_key(filename=filename, dataset_version=dataset_version)


def _legacy_checkpoint_s3_key(dataset_version: str) -> str:
    """The untagged key every machine used before the machine_tag() fallback
    above existed. Consulted once, only as a migration read, so a machine
    that was relying on that untagged key (no --checkpoint-tag ever passed)
    doesn't appear to lose all its accumulated progress the first time it
    loads under its new, automatically-namespaced key."""
    return s3w.checkpoint_key(filename="jarvis_checkpoint.json", dataset_version=dataset_version)


def _load_checkpoint_state(args: argparse.Namespace) -> dict:
    default = _checkpoint_template(args)
    checkpoint_path = Path(args.checkpoint)
    explicit_tag = getattr(args, "checkpoint_tag", "")
    key = _checkpoint_s3_key(args.dataset_version, explicit_tag)
    if s3w.S3_BUCKET_URI:
        if s3w.object_exists(key):
            checkpoint = s3w.get_json(key)
            _save_json(checkpoint_path, checkpoint)
            return checkpoint
        if not explicit_tag:
            legacy_key = _legacy_checkpoint_s3_key(args.dataset_version)
            if s3w.object_exists(legacy_key):
                checkpoint = s3w.get_json(legacy_key)
                _save_json(checkpoint_path, checkpoint)
                return checkpoint
    return _load_json(checkpoint_path, default)


def _save_checkpoint_state(args: argparse.Namespace, checkpoint: dict) -> None:
    checkpoint_path = Path(args.checkpoint)
    _save_json(checkpoint_path, checkpoint)
    if s3w.S3_BUCKET_URI:
        s3w.put_json(
            _checkpoint_s3_key(args.dataset_version, getattr(args, "checkpoint_tag", "")),
            checkpoint,
        )


def _remote_pipeline_args(args: argparse.Namespace) -> list[str]:
    return [
        "--dataset-version",
        args.dataset_version,
        "--model-count",
        str(args.model_count),
        "--samples-per-model",
        str(args.samples_per_model),
        "--languages",
        args.languages,
        "--discover-limit",
        str(args.discover_limit),
        "--discover-step",
        str(args.discover_step),
        "--discover-max-limit",
        str(args.discover_max_limit),
        "--hybrid-ratio",
        str(args.hybrid_ratio),
        "--checkpoint",
        args.checkpoint,
        "--worker-id-prefix",
        args.worker_id_prefix,
        "--split-strategy",
        args.split_strategy,
        "--types",
        args.types,
    ]


def _run_remote(args: argparse.Namespace) -> int:
    db_path = reg.DB_PATH
    reg.init_db(db_path)
    seed_sources()

    checkpoint = _load_checkpoint_state(args)
    checkpoint.setdefault("cells", {})
    checkpoint.setdefault("completed_type_language", [])
    checkpoint.setdefault("types", _parse_types(args.types))

    paused = _pause_unsuitable_hf_sources(db_path)
    if paused:
        print(f"[jarvis-remote] paused {paused} unsuitable HF source(s)")

    target_languages = parse_languages(args.languages)
    if checkpoint.get("selection_version") != _SELECTION_VERSION:
        print("[jarvis-remote] stale model selection — re-discovering with language-aware picks")
        checkpoint.pop("selected_sources", None)
        checkpoint.pop("candidate_sources", None)
        checkpoint["selection_version"] = _SELECTION_VERSION
    candidate_sources = _prune_selected_sources(checkpoint.get("candidate_sources") or [], db_path)
    seeded = _prune_selected_sources(checkpoint.get("selected_sources") or [], db_path)
    if len(candidate_sources) >= 40 and len(seeded) >= 1:
        selected_sources = seeded
    else:
        candidate_sources, selected_sources = discover_runnable_sources(
            target_count=args.model_count,
            start_limit=args.discover_limit,
            limit_step=args.discover_step,
            max_limit=args.discover_max_limit,
            db_path=db_path,
            languages=target_languages,
            seed=seeded or candidate_sources,
        )
    if (
        candidate_sources != checkpoint.get("candidate_sources")
        or selected_sources != checkpoint.get("selected_sources")
    ):
        checkpoint["candidate_sources"] = candidate_sources
        checkpoint["selected_sources"] = selected_sources
        _save_checkpoint_state(args, checkpoint)
    print(f"[jarvis-remote] using {len(selected_sources)} model(s):")
    for sid in selected_sources:
        row = reg.get_source(sid, db_path=db_path)
        print(f"  - {sid} ({row['name'] if row else 'unknown'})")

    # activate_only()'s cancellation must only ever touch pipeline_runs this
    # orchestrator itself created (across this cycle and any prior ones for
    # the same dataset_version) — never a completely different process's
    # concurrently-planned work (e.g. a targeted volume-boost pass), which it
    # used to wipe out with no way to tell the two apart.
    own_run_ids: set[str] = {
        c["pipeline_run_id"] for c in checkpoint["cells"].values() if c.get("pipeline_run_id")
    }
    activate_only(set(selected_sources), db_path=db_path, only_run_ids=own_run_ids)

    share_mode = DEFAULT_SHARE_MODE
    share_ratio = 0.5
    for dataset_type in _parse_types(args.types):
        variant = _variant_for_type(dataset_type)
        for language_code in parse_languages(args.languages):
            cell_id = f"{args.dataset_version}__{dataset_type}__{language_code}"
            cell = checkpoint["cells"].get(cell_id) or {}
            if cell.get("status") == "completed":
                print(f"[jarvis-remote] skip completed cell {cell_id}")
                continue
            print(f"\n[jarvis-remote] cell {cell_id}")
            checkpoint["cells"][cell_id] = {
                "status": "running",
                "started_at": cell.get("started_at") or _now(),
                "base_dataset_version": args.dataset_version,
                "dataset_type": dataset_type,
                "dataset_variant": variant,
                "share_mode": share_mode,
                "share_ratio": share_ratio,
                "language_code": language_code,
            }
            _save_checkpoint_state(args, checkpoint)
            cell_sources: list[str] = []
            try:
                cell_sources = _pick_sources_for_language(
                    candidate_sources,
                    language_code,
                    args.model_count,
                    db_path,
                    dataset_type=dataset_type,
                )
                if not cell_sources:
                    raise RuntimeError(
                        f"no selected models support language {language_code!r} "
                        f"(from {len(candidate_sources)} candidates)"
                    )
                print(
                    f"  [cell models] {len(cell_sources)}/{len(selected_sources)} "
                    f"for language={language_code}"
                )
                activate_only(set(cell_sources), db_path=db_path, only_run_ids=own_run_ids)
                # Total budget stays args.samples_per_model * len(cell_sources) (the
                # cell's overall volume is unchanged); hierarchical_budget only
                # redistributes it among cell_sources by each source's importance
                # tier. A source with no tier set resolves to 1.0x, so with an
                # all-standard cell this returns the exact same flat per-source
                # count as before (see allocation_planning.py's module docstring).
                per_source_n = hierarchical_budget(
                    args.samples_per_model * len(cell_sources),
                    [reg.get_source(sid, db_path=db_path) for sid in cell_sources],
                )

                run_ids: list[str] = []
                status_counts: dict[str, int] = {}
                if dataset_type == "mixed":
                    # C — provider-scoped shared transcripts, mixed cells only.
                    # Every model belonging to the SAME provider synthesizes the
                    # identical transcript set (share_mode='shared' forced per
                    # group) so its outputs are directly comparable model-to-
                    # model within that provider; different providers' groups
                    # draw different transcript chunks from each other
                    # (plan_from_transcripts' pool_offset) instead of every
                    # group repeating the same top-N sentences. This is
                    # unrelated to share_mode='mixed' (a different, pre-
                    # existing whole-cell transcript-sharing mode) — every
                    # other dataset_type is untouched by this branch.
                    groups = _group_sources_by_provider(cell_sources, db_path)
                    print(f"  [mixed cell] {len(groups)} provider group(s): {list(groups.keys())}")
                    group_pool_needs: dict[str, int] = {}
                    total_pool_need = 0
                    for provider, group_sids in groups.items():
                        group_n = {sid: per_source_n[sid] for sid in group_sids}
                        needed = tp.pool_size_for_allocation_variable(
                            group_n, len(group_sids), share_mode="shared", share_ratio=share_ratio
                        )
                        group_pool_needs[provider] = needed
                        total_pool_need += needed
                    transcript_counts = _generate_transcripts_until_ready(
                        dataset_variant=variant,
                        language_code=language_code,
                        pool_need=total_pool_need,
                        hybrid_ratio=args.hybrid_ratio,
                        db_path=db_path,
                    )
                    pool_cursor = 0
                    for provider, group_sids in groups.items():
                        group_n = {sid: per_source_n[sid] for sid in group_sids}
                        group_run_id = plan_from_transcripts(
                            source_ids=group_sids,
                            n_per_source=group_n,
                            prompt_version=None,
                            dataset_variant=variant,
                            share_mode="shared",
                            share_ratio=share_ratio,
                            hybrid_ratio=args.hybrid_ratio,
                            languages=[language_code],
                            pool_offset=pool_cursor,
                            db_path=db_path,
                            dataset_version=args.dataset_version,
                            base_dataset_version=args.dataset_version,
                            dataset_type=dataset_type,
                        )
                        pool_cursor += group_pool_needs[provider]
                        own_run_ids.add(group_run_id)
                        run_ids.append(group_run_id)
                        _launch_workers_for_run(
                            group_run_id,
                            dataset_type=dataset_type,
                            language_code=language_code,
                            args=args,
                            worker_id_suffix=f"-{_safe_slug(provider)}",
                        )
                        group_status = reg.job_status_counts(pipeline_run_id=group_run_id, db_path=db_path)
                        for status, n in group_status.items():
                            status_counts[status] = status_counts.get(status, 0) + n
                else:
                    pool_need = tp.pool_size_for_allocation_variable(
                        per_source_n,
                        len(cell_sources),
                        share_mode=share_mode,
                        share_ratio=share_ratio,
                    )
                    transcript_counts = _generate_transcripts_until_ready(
                        dataset_variant=variant,
                        language_code=language_code,
                        pool_need=pool_need,
                        hybrid_ratio=args.hybrid_ratio,
                        db_path=db_path,
                    )
                    run_id = plan_from_transcripts(
                        source_ids=cell_sources,
                        n_per_source=per_source_n,
                        prompt_version=None,
                        dataset_variant=variant,
                        share_mode=share_mode,
                        share_ratio=share_ratio,
                        hybrid_ratio=args.hybrid_ratio,
                        languages=[language_code],
                        db_path=db_path,
                        dataset_version=args.dataset_version,
                        base_dataset_version=args.dataset_version,
                        dataset_type=dataset_type,
                    )
                    own_run_ids.add(run_id)
                    run_ids.append(run_id)
                    _launch_workers_for_run(
                        run_id, dataset_type=dataset_type, language_code=language_code, args=args,
                    )
                    status_counts = reg.job_status_counts(pipeline_run_id=run_id, db_path=db_path)

                # A clean subprocess exit doesn't guarantee every planned job ran —
                # run_worker's own idle-exit conflates "queue genuinely drained" with
                # "sources got paused mid-run", which used to happen almost
                # immediately due to the circuit breaker's now-fixed all-time-history
                # bug. Report the real state instead of blindly trusting exit code 0.
                leftover = sum(status_counts.get(s, 0) for s in ("pending", "claimed", "running"))
                cell_status = "completed" if leftover == 0 else "completed_with_pending"
                if leftover:
                    print(
                        f"  [warn] cell {cell_id} finished with {leftover} job(s) still "
                        f"unprocessed (status_counts={status_counts}) — some sources likely "
                        "got paused mid-run; rerun this cell to pick up the rest"
                    )
                checkpoint["cells"][cell_id] = {
                    **checkpoint["cells"][cell_id],
                    "status": cell_status,
                    "ended_at": _now(),
                    "pipeline_run_id": run_ids[0] if run_ids else None,
                    "pipeline_run_ids": run_ids,
                    "transcript_counts": transcript_counts,
                    "job_status_counts": status_counts,
                }
                completed_key = f"{dataset_type}:{language_code}"
                if cell_status == "completed" and completed_key not in checkpoint["completed_type_language"]:
                    checkpoint["completed_type_language"].append(completed_key)
                _save_checkpoint_state(args, checkpoint)
            except Exception as exc:
                checkpoint["cells"][cell_id] = {
                    **checkpoint["cells"][cell_id],
                    "status": "failed",
                    "ended_at": _now(),
                    "error": str(exc),
                }
                _save_checkpoint_state(args, checkpoint)
                print(f"  [cell failed] {exc}")
                continue
            finally:
                _update_session_excluded(cell_sources, dataset_type, db_path)

    env = _subprocess_env(args.dataset_version)
    _run_subprocess(
        [sys.executable, "-m", "pipeline", "manifest", "--split-strategy", args.split_strategy],
        env=env,
    )
    _run_subprocess([sys.executable, "-m", "pipeline", "eval-report"], env=env)
    _run_subprocess([sys.executable, "export_master_csv_combined.py"], env=env)

    checkpoint["ended_at"] = _now()
    _save_checkpoint_state(args, checkpoint)
    print(
        f"[jarvis-remote] complete. checkpoint={args.checkpoint} "
        f"s3={_checkpoint_s3_key(args.dataset_version, getattr(args, 'checkpoint_tag', ''))}"
    )
    return 0


def _launch_remote(args: argparse.Namespace) -> int:
    client = JarvisClient.from_env()
    if args.dry_run_launcher:
        if not client.remote_workdir:
            raise RuntimeError("Missing required Jarvis env var for dry run: JARVIS_REMOTE_WORKDIR")
    else:
        client.validate()
    remote_args = _remote_pipeline_args(args)
    command = client.build_remote_command(remote_args)
    if args.dry_run_launcher:
        print(command)
        return 0
    print("[jarvis-launcher] starting/resuming instance...")
    client.start_instance()
    ready = client.wait_until_ready()
    print(f"[jarvis-launcher] instance ready: {ready}")
    submit_payload = client.submit_command(command)
    print(f"[jarvis-launcher] submitted: {submit_payload}")
    final = client.wait_for_run(submit_payload)
    print(f"[jarvis-launcher] remote run complete: {final}")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the full Jarvis dataset automation flow.")
    p.add_argument("--dataset-version", required=True, help="Base dataset version prefix, e.g. datasetversion1")
    p.add_argument("--model-count", type=int, default=50)
    p.add_argument("--samples-per-model", type=int, default=50)
    p.add_argument(
        "--languages",
        default="en,es,ru,hi,zh,fr,de,pt,it,uk",
    )
    p.add_argument("--discover-limit", type=int, default=40)
    p.add_argument("--discover-step", type=int, default=20)
    p.add_argument("--discover-max-limit", type=int, default=200)
    p.add_argument("--hybrid-ratio", type=float, default=0.5)
    p.add_argument("--checkpoint", default=str(CHECKPOINT_DEFAULT))
    p.add_argument("--worker-id-prefix", default="jarvis")
    p.add_argument("--split-strategy", choices=("hash", "held_out_source", "both"), default="both")
    p.add_argument(
        "--types",
        default="normal,noise,mixed,single",
        help="Dataset types: normal, noise (near_silent), mixed (hybrid), single (one-word)",
    )
    p.add_argument("--remote-mode", action="store_true", help="Internal mode: run the heavy pipeline on Jarvis")
    p.add_argument("--dry-run-launcher", action="store_true", help="Print the remote command instead of calling Jarvis")
    p.add_argument(
        "--workers-per-cell",
        type=int,
        default=1,
        help="Concurrent worker processes launched per cell. Default 1 preserves "
        "today's exact sequential behavior; >1 opts into intra-cell concurrency "
        "(see _run_subprocess_pool).",
    )
    p.add_argument(
        "--gpu-count",
        type=int,
        default=1,
        help="Physical GPUs on this machine, used to round-robin CUDA_VISIBLE_DEVICES "
        "across --workers-per-cell workers so they don't all pile onto GPU 0.",
    )
    p.add_argument(
        "--checkpoint-tag",
        default="",
        help="Suffix distinguishing this machine's S3 checkpoint file from another "
        "machine's, when multiple VMs share the same --dataset-version. Does NOT "
        "affect the data path itself (base_dataset_version), only the checkpoint key.",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return _run_remote(args) if args.remote_mode else _launch_remote(args)


if __name__ == "__main__":
    raise SystemExit(main())
