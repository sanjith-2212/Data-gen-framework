"""Transcript pool selection and per-source allocation for TTS job planning.

Supports dataset variants (normal / near_silent / hybrid) and transcript sharing
modes (shared / unique / mixed) used by plan_from_transcripts and pipeline.runners.
"""
from __future__ import annotations

import re
from typing import Any, Optional, Sequence

import registry as reg
from stable_hash import stable_index

DATASET_VARIANTS = ("normal", "near_silent", "hybrid", "single")
USER_DATASET_TYPES = ("normal", "noise", "mixed", "single")
SHARE_MODES = ("shared", "unique", "mixed")
UTTERANCE_KINDS = ("normal", "near_silent", "single")

_TYPE_TO_VARIANT = {
    "normal": "normal",
    "noise": "near_silent",
    "mixed": "hybrid",
    "single": "single",
}


def type_to_variant(dataset_type: str) -> str:
    key = (dataset_type or "normal").strip().lower()
    if key in DATASET_VARIANTS:
        return key
    if key not in USER_DATASET_TYPES:
        raise ValueError(f"dataset_type must be one of {USER_DATASET_TYPES}, got {key!r}")
    return _TYPE_TO_VARIANT[key]


def list_transcript_ids(
    *,
    limit: int,
    utterance_kind: Optional[str] = None,
    language_code: Optional[str] = None,
    prompt_version: Optional[str] = None,
    prompt_versions: Optional[Sequence[str]] = None,
    gen_model: Optional[str] = None,
    offset: int = 0,
    db_path: str = reg.DB_PATH,
) -> list[str]:
    """Return transcript IDs matching filters, newest first.

    `offset` skips the first N matches in that same ordering — used by C's
    provider-scoped mixed-cell transcript sharing (see
    select_transcript_pool's `offset` param) so different provider-groups in
    the same cell draw different, non-overlapping consecutive slices of the
    same ordered pool instead of every group getting the identical top-N.
    """
    clauses: list[str] = []
    params: list = []
    if utterance_kind:
        clauses.append("utterance_kind=?")
        params.append(utterance_kind)
    if language_code:
        clauses.append("language_code=?")
        params.append(language_code)
    if prompt_version == "any":
        pass
    elif prompt_version:
        clauses.append("prompt_version=?")
        params.append(prompt_version)
    elif prompt_versions:
        placeholders = ",".join("?" * len(prompt_versions))
        clauses.append(f"prompt_version IN ({placeholders})")
        params.extend(prompt_versions)
    if gen_model:
        clauses.append("gen_model=?")
        params.append(gen_model)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)
    params.append(max(0, int(offset)))
    with reg.get_conn(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT transcript_id FROM transcripts
            {where}
            ORDER BY created_at DESC, transcript_id
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
    return [r["transcript_id"] for r in rows]


def select_transcript_pool(
    n: int,
    *,
    dataset_variant: str = "normal",
    hybrid_ratio: float = 0.5,
    utterance_kind: Optional[str] = None,
    language_code: Optional[str] = None,
    languages: Optional[Sequence[str]] = None,
    prompt_version: Optional[str] = None,
    prompt_versions: Optional[Sequence[str]] = None,
    gen_model: Optional[str] = None,
    offset: int = 0,
    db_path: str = reg.DB_PATH,
) -> list[str]:
    """Pick `n` transcript IDs for a planning run.

    `offset` (default 0, i.e. today's behavior) only affects the hybrid
    variant's primary near_silent/normal selection — see C's provider-scoped
    mixed-cell transcript sharing in jarvis_orchestrator.py, the one caller
    that passes something other than 0. Every other variant, and hybrid's own
    English-fallback top-up queries, ignore it: those are short-pool safety
    nets that should always grab from the start of the pool, not skip ahead
    into transcripts that may not exist.
    """
    variant = (dataset_variant or "normal").lower()
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"dataset_variant must be one of {DATASET_VARIANTS}, got {variant!r}")

    lang_list = [language_code] if language_code else list(languages or [])
    effective_language = lang_list[0] if len(lang_list) == 1 else language_code
    if len(lang_list) > 1:
        from balance_planning import balance_plan, interleave_by_language

        quotas = balance_plan(n, lang_list)
        by_lang: dict[str, list[str]] = {}
        for lang, quota in quotas.items():
            if quota <= 0:
                continue
            by_lang[lang] = select_transcript_pool(
                quota,
                dataset_variant=variant,
                hybrid_ratio=hybrid_ratio,
                utterance_kind=utterance_kind,
                language_code=lang,
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
        merged = interleave_by_language(by_lang)
        if len(merged) < n:
            print(
                f"  [warn] language pool short for {lang_list}: "
                f"need {n}, have {len(merged)} — filling from any language"
            )
            extra = list_transcript_ids(
                limit=n - len(merged),
                utterance_kind=utterance_kind or ("near_silent" if variant == "near_silent" else None),
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
            seen = set(merged)
            for tid in extra:
                if tid not in seen:
                    merged.append(tid)
                    seen.add(tid)
                if len(merged) >= n:
                    break
        return merged[:n]

    if utterance_kind:
        ids = list_transcript_ids(
            limit=n,
            utterance_kind=utterance_kind,
            language_code=effective_language,
            prompt_version=prompt_version,
            prompt_versions=prompt_versions,
            gen_model=gen_model,
            db_path=db_path,
        )
        if len(ids) < n:
            raise RuntimeError(
                f"need {n} transcripts (utterance_kind={utterance_kind!r}"
                f"{f', language_code={language_code!r}' if language_code else ''}), found {len(ids)}"
            )
        return ids

    if variant == "normal":
        ids = list_transcript_ids(
            limit=n,
            utterance_kind="normal",
            language_code=effective_language,
            prompt_version=prompt_version,
            prompt_versions=prompt_versions,
            gen_model=gen_model,
            db_path=db_path,
        )
        if effective_language and len(ids) < n:
            print(
                f"  [warn] only {len(ids)} normal transcripts for language={effective_language}; "
                "falling back to English"
            )
            ids = list_transcript_ids(
                limit=n,
                utterance_kind="normal",
                language_code="en",
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
        return ids

    if variant == "single":
        ids = list_transcript_ids(
            limit=n,
            utterance_kind="single",
            language_code=effective_language,
            prompt_version=prompt_version,
            prompt_versions=prompt_versions,
            gen_model=gen_model,
            db_path=db_path,
        )
        if len(ids) < n:
            from bulk_seed_transcripts import seed_bulk_transcripts

            seed_bulk_transcripts(
                n - len(ids) + 10,
                utterance_kind="single",
                language_code=effective_language or "en",
                db_path=db_path,
            )
            ids = list_transcript_ids(
                limit=n,
                utterance_kind="single",
                language_code=effective_language,
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
        if len(ids) < n:
            raise RuntimeError(
                f"need {n} single-word transcripts"
                f"{f' for language={effective_language!r}' if effective_language else ''}, "
                f"found {len(ids)}"
            )
        return ids

    if variant == "near_silent":
        ids = list_transcript_ids(
            limit=n,
            utterance_kind="near_silent",
            language_code=effective_language,
            prompt_version=prompt_version,
            prompt_versions=prompt_versions,
            gen_model=gen_model,
            db_path=db_path,
        )
        if effective_language and len(ids) < n:
            print(
                f"  [warn] only {len(ids)} near_silent transcripts for language={effective_language}; "
                "falling back to English"
            )
            ids = list_transcript_ids(
                limit=n,
                utterance_kind="near_silent",
                language_code="en",
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
        if len(ids) < n:
            raise RuntimeError(
                f"need {n} near_silent transcripts"
                f"{f' for language={effective_language!r}' if effective_language else ''}, "
                f"found {len(ids)}"
            )
        return ids

    # hybrid: mix near_silent + normal
    ratio = max(0.0, min(1.0, float(hybrid_ratio)))
    n_silent = int(round(n * ratio))
    n_normal = n - n_silent
    silent_ids = list_transcript_ids(
        limit=n_silent,
        utterance_kind="near_silent",
        language_code=effective_language,
        prompt_version=prompt_version,
        prompt_versions=prompt_versions,
        gen_model=gen_model,
        offset=offset,
        db_path=db_path,
    )
    normal_ids = list_transcript_ids(
        limit=n_normal,
        utterance_kind="normal",
        language_code=effective_language,
        prompt_version=prompt_version,
        prompt_versions=prompt_versions,
        gen_model=gen_model,
        offset=offset,
        db_path=db_path,
    )
    # Last-resort fallback (mirrors the normal/near_silent branches above): if the
    # target language's pool is still short after generation, fill the gap from
    # English rather than hard-failing the whole cell.
    if effective_language and effective_language != "en":
        if len(silent_ids) < n_silent:
            print(
                f"  [warn] only {len(silent_ids)} near_silent transcripts for "
                f"language={effective_language}; filling remainder from English"
            )
            extra = list_transcript_ids(
                limit=n_silent - len(silent_ids),
                utterance_kind="near_silent",
                language_code="en",
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
            silent_ids = silent_ids + extra
        if len(normal_ids) < n_normal:
            print(
                f"  [warn] only {len(normal_ids)} normal transcripts for "
                f"language={effective_language}; filling remainder from English"
            )
            extra = list_transcript_ids(
                limit=n_normal - len(normal_ids),
                utterance_kind="normal",
                language_code="en",
                prompt_version=prompt_version,
                prompt_versions=prompt_versions,
                gen_model=gen_model,
                db_path=db_path,
            )
            normal_ids = normal_ids + extra
    if len(silent_ids) < n_silent or len(normal_ids) < n_normal:
        raise RuntimeError(
            f"hybrid pool short: need {n_silent} near_silent + {n_normal} normal, "
            f"have {len(silent_ids)} + {len(normal_ids)}"
        )
    return silent_ids + normal_ids


def allocate_transcripts_for_sources(
    pool: list[str],
    source_ids: list[str],
    *,
    share_mode: str = "shared",
    share_ratio: float = 0.5,
    n_per_source: int,
) -> dict[str, list[str]]:
    """Map each source_id to the transcript IDs it should synthesize."""
    mode = (share_mode or "shared").lower()
    if mode not in SHARE_MODES:
        raise ValueError(f"share_mode must be one of {SHARE_MODES}, got {mode!r}")
    if not source_ids:
        return {}
    n_sources = len(source_ids)

    if mode == "shared":
        chunk = pool[:n_per_source]
        if len(chunk) < n_per_source:
            raise RuntimeError(f"shared mode needs {n_per_source} transcripts, have {len(pool)}")
        return {sid: chunk[:] for sid in source_ids}

    if mode == "unique":
        need = n_per_source * n_sources
        if len(pool) < need:
            raise RuntimeError(
                f"unique mode needs {need} transcripts ({n_per_source} x {n_sources}), "
                f"have {len(pool)}"
            )
        return {
            sid: pool[i * n_per_source : (i + 1) * n_per_source]
            for i, sid in enumerate(source_ids)
        }

    # mixed: share_ratio of each source's budget is shared; rest unique per source
    ratio = max(0.0, min(1.0, float(share_ratio)))
    shared_n = int(round(n_per_source * ratio))
    shared_n = min(shared_n, n_per_source)
    unique_n = n_per_source - shared_n
    need = shared_n + unique_n * n_sources
    if len(pool) < need:
        raise RuntimeError(
            f"mixed mode needs {need} transcripts "
            f"(shared={shared_n}, unique={unique_n} x {n_sources}), have {len(pool)}"
        )
    shared = pool[:shared_n]
    unique_pool = pool[shared_n : shared_n + unique_n * n_sources]
    out: dict[str, list[str]] = {}
    for i, sid in enumerate(source_ids):
        unique_slice = (
            unique_pool[i * unique_n : (i + 1) * unique_n] if unique_n else []
        )
        out[sid] = shared + unique_slice
    return out


def allocate_single_word_per_source(
    pool: list[str],
    source_ids: list[str],
    *,
    n_per_source: int,
    db_path: str = reg.DB_PATH,
) -> dict[str, list[str]]:
    """One word per model, not the whole single-word vocabulary per model.

    allocate_transcripts_for_sources' "shared" mode hands every source the
    identical chunk of the pool — for the single-word vocabulary (hello, bank,
    card, wait, ...) that means every model cycles through the entire list,
    which is backwards from what a "single word" cell is meant to test: each
    model should be known for saying ONE word, consistently, across every take
    and every restart — not a sampler of the whole vocabulary. Comparing "does
    this word sound real" only means something if the word doesn't change
    under you.

    The word choice is a stable hash of source_id, not random.choice: rerunning
    planning (a fresh cell, a restart, a different day) must not reshuffle
    which word a given model is associated with.
    """
    if not source_ids:
        return {}
    by_word: dict[str, list[str]] = {}
    for tid in pool:
        row = reg.get_transcript(tid, db_path=db_path)
        if row is None:
            continue
        text = row["text"]
        # Pre-fix rows (see generate_single_word_texts) glued a disambiguating
        # counter straight onto the spoken word — "thanks44" instead of
        # "thanks" — because the row still exists, grouping by raw text would
        # hand some model a garbage word as its permanent assigned word.
        if re.search(r"[0-9]+$", text):
            continue
        by_word.setdefault(text, []).append(tid)
    words = sorted(by_word)
    if not words:
        return {sid: [] for sid in source_ids}
    out: dict[str, list[str]] = {}
    for sid in source_ids:
        word = words[stable_index(sid, len(words))]
        out[sid] = by_word[word][:n_per_source]
    return out


def pool_size_for_allocation(
    n_per_source: int,
    n_sources: int,
    *,
    share_mode: str = "shared",
    share_ratio: float = 0.5,
) -> int:
    """Minimum transcript pool size for the given share mode and source count."""
    if n_sources <= 0:
        return 0
    mode = (share_mode or "shared").lower()
    if mode == "shared":
        return n_per_source
    if mode == "unique":
        return n_per_source * n_sources
    ratio = max(0.0, min(1.0, float(share_ratio)))
    shared_n = min(int(round(n_per_source * ratio)), n_per_source)
    unique_n = n_per_source - shared_n
    return shared_n + unique_n * n_sources


def pool_size_for_allocation_variable(
    n_per_source_map: dict[str, int],
    n_sources: int,
    *,
    share_mode: str = "shared",
    share_ratio: float = 0.5,
) -> int:
    """Variant of pool_size_for_allocation() for a per-source budget map (see
    allocation_planning.hierarchical_budget) instead of one uniform count.

    Deliberately delegates to pool_size_for_allocation() using max(map.values())
    as the uniform ceiling, rather than reimplementing per-mode pool-sizing
    logic for variable budgets — allocate_transcripts_for_sources()/
    allocate_single_word_per_source() are called the same way (n_per_source=
    that same max), and each source's assigned list is truncated down to its
    own real budget afterward in plan_from_transcripts.py. This over-provisions
    the pool for any source below the max (a harmless handful of unused
    transcript rows), in exchange for touching zero allocation-function
    internals — those functions' existing scalar-n_per_source contracts and
    every other caller of them are completely unaffected.
    """
    if not n_per_source_map:
        return 0
    n_max = max(0, max(n_per_source_map.values()))
    return pool_size_for_allocation(n_max, n_sources, share_mode=share_mode, share_ratio=share_ratio)


# Duration buckets and targets mirrored from dataset_validate.py's
# DURATION_BUCKET_TARGETS — kept as two separate constants (not one shared
# import) since dataset_validate.py is a read-only QA report and this module
# is on the live job-planning path; duplicating a small dict is cheaper than
# adding a cross-dependency between an offline report and production planning.
DURATION_BUCKET_TARGETS = {
    "1-2s": 0.05,
    "2-4s": 0.20,
    "4-8s": 0.35,
    "8-15s": 0.25,
    "15-30s": 0.10,
    "30-60s": 0.05,
}


def _duration_bucket(duration: float) -> str:
    if duration < 2:
        return "1-2s"
    if duration < 4:
        return "2-4s"
    if duration < 8:
        return "4-8s"
    if duration < 15:
        return "8-15s"
    if duration < 30:
        return "15-30s"
    return "30-60s"


def duration_bucket_fill(
    source_id: str, dataset_type: Optional[str] = None, db_path: str = reg.DB_PATH
) -> dict[str, dict]:
    """Actual vs target duration-bucket fill for one source's validated samples
    so far, optionally scoped to one dataset_type. Read-only utility — reports
    the gap, does not itself request/generate anything.

    NOTE: this is deliberately not yet wired into
    jarvis_orchestrator._generate_transcripts_until_ready's shortfall
    calculation. Doing so safely requires curriculum content actually
    authored with target_duration_bucket hints (see transcript_gen.py's
    persist_items) to have real per-model duration variance to correct
    against — wiring it in blind, with no such content yet, would just add
    complexity to an already-intricate function for zero present effect.
    Intended as the next step once duration-targeted curriculum batches
    exist; at that point, remember share_mode="shared" (today's cell
    default) gives every model the identical transcript chunk, which
    structurally defeats per-model duration correction — cells using this
    need share_mode="unique" or "mixed" instead (already fully supported,
    no new plumbing needed for that part).
    """
    query = (
        "SELECT sm.duration FROM samples sm JOIN jobs j ON j.job_id = sm.job_id "
        "WHERE sm.source_id=? AND sm.validation_status='passed' AND sm.duration IS NOT NULL"
    )
    params: list = [source_id]
    if dataset_type:
        query += " AND json_extract(j.generation_config, '$.dataset_type')=?"
        params.append(dataset_type)
    with reg.get_conn(db_path) as conn:
        durations = [r[0] for r in conn.execute(query, params).fetchall()]

    counts = {bucket: 0 for bucket in DURATION_BUCKET_TARGETS}
    for d in durations:
        counts[_duration_bucket(d)] += 1
    total = len(durations) or 1
    return {
        bucket: {
            "count": counts[bucket],
            "actual_fraction": round(counts[bucket] / total, 3),
            "target_fraction": target,
            "overfull": counts[bucket] / total > target,
        }
        for bucket, target in DURATION_BUCKET_TARGETS.items()
    }


def planning_tags(
    *,
    dataset_variant: str,
    share_mode: str,
    share_ratio: float,
    hybrid_ratio: float = 0.5,
    language_label: Optional[str] = None,
    transcript_row: Optional[Any] = None,
) -> dict:
    """Generation-config tags stamped on every planned job.

    Deliberately does NOT include dataset_version/base_dataset_version, even
    though pipeline.runners.plan_tts (one caller) needs them and used to be
    missing them: plan_from_transcripts.py (the OTHER caller — the live
    jarvis_orchestrator.py production path) already sets both correctly in
    its own config dict BEFORE spreading **planning_tags(...) into it. A
    version briefly added them here, and because later keys in the same dict
    literal win, that silently overwrote plan_from_transcripts.py's correct
    value with this module's own "v1" default on every live job for as long
    as it was deployed — a real, active mistagging incident, not a
    theoretical risk. Each caller must set these two keys itself, before
    spreading this function's return value, exactly as plan_from_transcripts.py
    already does.
    """
    tags = {
        "dataset_variant": dataset_variant,
        "transcript_share_mode": share_mode,
        "share_ratio": float(share_ratio),
        "hybrid_ratio": float(hybrid_ratio),
    }
    if language_label:
        tags["language_label"] = language_label
    if transcript_row is not None:
        tags["utterance_kind"] = transcript_row["utterance_kind"] or "normal"
        if transcript_row["speech_variant"]:
            tags["speech_variant"] = transcript_row["speech_variant"]
        if transcript_row["language_code"]:
            tags["language_label"] = transcript_row["language_code"]
    return tags
