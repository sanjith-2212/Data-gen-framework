"""Configurable combinatorial generation caps: voices x languages x speeds x
files-per-combination, by model class (commercial vs. open-source), plus a
separate voice-cloning cap and a prompt-category taxonomy mapping.

Sibling to allocation_planning.py: that module is budget *sizing* (how much
of a cell's total goes to each source); this one is *filtering* (which
distinct voices/languages/speeds/prompt-category tuples a given source is
allowed to touch at all, and how many files land on each such tuple).

Config-driven via config/combination_caps.json — ships dormant: a missing
config file, missing model class, or missing key all mean uncapped, never an
error (see load_caps()/caps_for_source()). These are maximum limits, not
mandatory targets — every cap here is a `continue`/None-return filter, never
something that forces MORE generation to hit a target.

This module defines no classes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import registry as reg
from model_classification import resolve_model_class

_DEFAULT_CAPS_PATH = Path(__file__).resolve().parent / "config" / "combination_caps.json"
_CACHE: dict = {}


def combination_caps_path() -> Path:
    override = os.getenv("COMBINATION_CAPS_PATH", "").strip()
    return Path(override) if override else _DEFAULT_CAPS_PATH


def load_caps(path: Optional[Path] = None) -> dict:
    """Parsed config/combination_caps.json, cached by resolved path. A
    missing/unparsable file -> {} (uncapped everywhere), never raises — every
    reader in this module treats a missing key the same way regardless of
    whether that's because one cap is unset or the whole file is absent."""
    p = path or combination_caps_path()
    key = str(p)
    if key in _CACHE:
        return _CACHE[key]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    _CACHE[key] = data
    return data


def caps_for_source(source_row, caps_config: Optional[dict] = None) -> dict:
    """This source's per-class cap dict (max_voices/max_languages/max_speeds/
    max_files_per_combination), or {} when its model class is unclassified
    (real-corpus/ingest sources, or any adapter resolve_model_class doesn't
    recognize) — those are never capped by this module."""
    caps_config = load_caps() if caps_config is None else caps_config
    model_class = resolve_model_class(source_row)
    if not model_class:
        return {}
    return caps_config.get(model_class, {}) or {}


def max_voices_for_source(source_row, caps_config: Optional[dict] = None) -> Optional[int]:
    """B5's voice-cloning cap (config's voice_cloning.max_source_speakers)
    overrides B1's per-class max_voices when this source has voice_cloning=1
    — both caps ultimately bound the same thing (how many distinct voice/
    reference-speaker identities a source may touch), so voice-cloning models
    use their own, separately-configured ceiling instead of stacking both.
    """
    caps_config = load_caps() if caps_config is None else caps_config
    is_voice_cloning = bool(source_row["voice_cloning"]) if "voice_cloning" in source_row.keys() else False
    if is_voice_cloning:
        vc = caps_config.get("voice_cloning", {}) or {}
        if vc.get("max_source_speakers"):
            return vc["max_source_speakers"]
    return caps_for_source(source_row, caps_config).get("max_voices")


def speed_variation_share(caps_config: Optional[dict] = None) -> Optional[float]:
    caps_config = load_caps() if caps_config is None else caps_config
    return caps_config.get("speed_variation_share")


# ---------------------------------------------------------------------------
# B1 / B5 — cumulative distinct-voice cap (per-class, or voice-cloning's own
# max_source_speakers when voice_cloning=1 — see max_voices_for_source above)
# ---------------------------------------------------------------------------

def used_voices(source_id: str, db_path: str) -> set:
    """Distinct voice_id values this source has ever been planned with, across
    all runs/cells — unscoped-by-run on purpose, same convention as
    used_languages, so a restart doesn't forget which voices already count
    against the cap."""
    try:
        with reg.get_conn(db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT voice_id FROM jobs WHERE source_id=?", (source_id,)
            ).fetchall()
        return {r["voice_id"] for r in rows if r["voice_id"]}
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# B2 — cumulative distinct-language cap (cross-cell, survives restarts)
# ---------------------------------------------------------------------------

def used_languages(source_id: str, db_path: str) -> set:
    """Distinct language_label values this source has ever been planned for,
    across all runs/cells — unscoped-by-run on purpose, same convention as
    model_selection._is_proven_dead, so a restart doesn't forget which
    languages already count against the cap."""
    try:
        with reg.get_conn(db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT json_extract(generation_config, '$.language_label') AS lang "
                "FROM jobs WHERE source_id=?",
                (source_id,),
            ).fetchall()
        return {r["lang"] for r in rows if r["lang"]}
    except Exception:
        # Never let a bookkeeping query block source selection.
        return set()


def exceeds_language_cap(
    source_row, language: str, db_path: str, caps_config: Optional[dict] = None
) -> bool:
    """True only when `language` would be a NEW language for this source AND
    adding it exceeds max_languages. An already-used language never counts
    against the cap — a source already generating French keeps generating
    French even after its language slots fill up; only fresh cross-cell
    expansion into additional languages is capped."""
    max_languages = caps_for_source(source_row, caps_config).get("max_languages")
    if not max_languages:
        return False
    used = used_languages(source_row["source_id"], db_path)
    if language in used:
        return False
    return len(used) >= max_languages


# ---------------------------------------------------------------------------
# B4 — files-per-combination cap, including prompt_category
# ---------------------------------------------------------------------------

def category_for_transcript(domain: Optional[str], scenario: Optional[str]) -> str:
    """Canonical prompt-category label (conversational/banking/random/names/
    numbers/long/code_switch) from a transcript's existing domain/scenario
    fields (already written by transcript_gen.py, never targeted by anything
    downstream until now). Keyword matching, not an exact lookup table — new
    curriculum content (H's follow-up authoring task) can use whatever
    domain/scenario strings read naturally, as long as they mention the
    obvious keyword. Falls back to 'conversational' (the largest, least likely
    to already be capped) for anything unrecognized — including today's
    'nonlexical'/near-silent domain and generic/legacy content — rather than
    guessing a smaller, more easily-exhausted bucket."""
    blob = f"{domain or ''} {scenario or ''}".strip().lower()
    # Single-word utterances (domain='single_word'/scenario='one_word', see
    # bulk_seed_transcripts.py) get their own category rather than falling
    # through to 'conversational' -- they're a structurally different kind of
    # content (isolated words, not sentences), and without this a model that
    # already exhausted its 'conversational' files-per-combination budget from
    # normal-type generation would be silently blocked from ever producing any
    # single-word content too, since both would share the same cap tuple.
    if "single_word" in blob or "one_word" in blob:
        return "single_word"
    if "bank" in blob:
        return "banking"
    if "code_switch" in blob or "code-switch" in blob or "codeswitch" in blob:
        return "code_switch"
    if "phonetic" in blob or "alphanumeric" in blob or "number" in blob or "digit" in blob:
        return "numbers"
    if "name" in blob:
        return "names"
    if "long" in blob:
        return "long"
    if "random" in blob:
        return "random"
    return "conversational"


def combination_counts(source_id: str, db_path: str) -> dict:
    """Existing (voice_id, language_label, requested_speed, prompt_category)
    -> count for a source, across all prior jobs (cumulative, same
    unscoped-by-run convention as used_languages/_is_proven_dead) — the
    starting point a caller then keeps incrementing in-memory for the rest of
    its own plan_from_transcripts() call, since jobs created in the same call
    aren't queryable back out until after this function has already run."""
    counts: dict = {}
    try:
        with reg.get_conn(db_path) as conn:
            rows = conn.execute(
                """
                SELECT j.voice_id AS voice_id,
                       json_extract(j.generation_config, '$.language_label') AS language_label,
                       json_extract(j.generation_config, '$.requested_speed') AS requested_speed,
                       t.domain AS domain, t.scenario AS scenario,
                       COUNT(*) AS n
                FROM jobs j
                JOIN transcripts t ON j.transcript_id = t.transcript_id
                WHERE j.source_id=?
                GROUP BY j.voice_id, language_label, requested_speed, t.domain, t.scenario
                """,
                (source_id,),
            ).fetchall()
        for r in rows:
            category = category_for_transcript(r["domain"], r["scenario"])
            key = (r["voice_id"], r["language_label"], r["requested_speed"], category)
            counts[key] = counts.get(key, 0) + r["n"]
    except Exception:
        return {}
    return counts


def exceeds_files_per_combination_cap(counts: dict, key: tuple, caps: Optional[dict]) -> bool:
    """`caps` is a source's already-resolved per-class cap dict (caps_for_source's
    return value) — callers resolve that once per source, not once per
    pairing, and pass it straight through rather than re-deriving it here."""
    max_files = (caps or {}).get("max_files_per_combination")
    if not max_files:
        return False
    return counts.get(key, 0) >= max_files
