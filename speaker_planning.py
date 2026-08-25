"""Cross-model speaker-identity grouping: shared / model-specific.

Nothing like this existed before this module — the only prior "held-out" concept
(split_config.py) withholds entire SOURCES/models from training, and the only prior
"shared" concept (transcript_planning.py's share_mode) shares TRANSCRIPT TEXT across
models. Neither operates on speaker/voice identity. This module is the new, separate
concept the data-balance spec asked for, composing with (not replacing) both.

A speaker_key groups one or more (source_id, voice_name) pairs — see
registry.speaker_voice_map — into one of two group_types:
  - 'shared': the same speaker identity used across SEVERAL models, so a
    detector/evaluator can compare model artifacts while holding speaker
    identity roughly constant. ~25% of speaker slots.
  - 'model_specific': one speaker_key per (source_id, voice_name), used on
    exactly one model — the majority of the corpus, ~75%.

A third tier ('held_out', reserving some speaker identities out of training
entirely for generalization testing) was designed and briefly implemented
alongside this, then deliberately dropped — not needed right now. If it comes
back later, `registry.speaker_identities.group_type`'s CHECK constraint already
permits 'held_out' as a value (harmless if unused), so re-adding it needs no
new migration, just restoring the slicing logic below.

Important, explicit simplification: this codebase has no acoustic-similarity
matching between models' voices, so "the same identity" for the shared tier is
grounded in the only cross-model-comparable attribute actually tracked today —
gender (voice_type). Two voices from different models sharing a speaker_key
means "treated as the same identity for balance purposes," not "acoustically
verified to be the same speaker." This is flagged here, not hidden.

Only adapters with a REAL multi-voice catalogue (i.e. not in
voice_planning.VOICE_CAP_EXEMPT_ADAPTERS) are eligible for the 'shared' tier —
sharing an identity across models requires each participating source to have a
distinguishable voice in the first place. Exempt-adapter sources (one synthetic
"default" voice each) only ever get 'model_specific' tags, since there's no
real distinguishable identity to share between them.

This module defines no classes.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import registry as reg
from stable_hash import stable_hex
from voice_planning import MODEL_VOICE_REGISTRY, VOICE_CAP_EXEMPT_ADAPTERS

_GENDER_FOR_VOICE_TYPE = {0: "female", 1: "male"}


def _stable_sort_key(source_id: str, voice_name: str) -> str:
    """Deterministic, not random — both VMs must independently derive identical
    speaker-group assignments with no coordination, since their output merges
    into one S3 bucket. See stable_hash.py for why this idiom is shared across
    every planning module that needs the same property."""
    return stable_hex(f"{source_id}:{voice_name}")


def _source_voices(db_path: str) -> List[Tuple[str, str, str, bool]]:
    """(source_id, voice_name, gender, shareable) for every real voice slot a
    currently-known source actually has, resolved through that source's own
    adapter_key against MODEL_VOICE_REGISTRY."""
    out: List[Tuple[str, str, str, bool]] = []
    for source in reg.list_sources(db_path=db_path):
        adapter_key = source["adapter_key"]
        voices = MODEL_VOICE_REGISTRY.get(adapter_key)
        if not voices:
            continue
        shareable = adapter_key not in VOICE_CAP_EXEMPT_ADAPTERS
        for v in voices:
            gender = _GENDER_FOR_VOICE_TYPE.get(v["voice_type"], "unknown")
            out.append((source["source_id"], v["name"], gender, shareable))
    return out


def assign_speaker_groups(
    ratios: Tuple[float, float] = (0.25, 0.75),
    *,
    shared_group_size: int = 4,
    db_path: str = reg.DB_PATH,
) -> Dict[str, int]:
    """One-shot (idempotent) speaker-group assignment over every currently-known
    source's voice catalogue. Safe to re-run: add_speaker_identity/
    add_speaker_voice_mapping are both INSERT OR IGNORE, so re-running after a
    new source is discovered only adds identities for the new voices, never
    reassigns or duplicates existing ones.

    `ratios` is (shared, model_specific) — must sum to ~1.0.

    `shared_group_size` is how many different sources' voice slots get bundled
    under one 'shared' speaker_key — must be >1 for "shared across models" to
    mean anything; each shared identity draws from as many *different* sources
    as are available in that gender bucket, up to this size.

    Returns counts by group_type, for the caller to print/verify.
    """
    shared_ratio, _model_specific_ratio = ratios
    all_voices = _source_voices(db_path)

    by_gender: Dict[str, List[Tuple[str, str, bool]]] = defaultdict(list)
    for source_id, voice_name, gender, shareable in all_voices:
        by_gender[gender].append((source_id, voice_name, shareable))

    counts = {"shared": 0, "model_specific": 0}

    for gender, entries in by_gender.items():
        # Deterministic ordering — sort by stable hash, not dict/list insertion
        # order, so this reproduces identically on both VMs regardless of each
        # VM's own source-discovery order.
        entries = sorted(entries, key=lambda e: _stable_sort_key(e[0], e[1]))
        shareable_entries = [e for e in entries if e[2]]
        exempt_entries = [e for e in entries if not e[2]]

        n = len(entries)
        n_shared = min(len(shareable_entries), round(n * shared_ratio))

        shared_slice = shareable_entries[:n_shared]
        model_specific_slice = exempt_entries + shareable_entries[n_shared:]
        model_specific_slice.sort(key=lambda e: _stable_sort_key(e[0], e[1]))

        # Group the shared slice into chunks of shared_group_size, each chunk
        # becoming one cross-model speaker_key spanning that many sources.
        for i in range(0, len(shared_slice), shared_group_size):
            chunk = shared_slice[i : i + shared_group_size]
            if len(chunk) < 2:
                # A lone leftover voice can't be "shared across models" with
                # nothing to share with — falls back to model_specific instead
                # of minting a degenerate one-member "shared" identity.
                model_specific_slice.extend(chunk)
                continue
            key = f"shared_{gender}_{_stable_sort_key(chunk[0][0], chunk[0][1])[:12]}"
            reg.add_speaker_identity(key, group_type="shared", gender=gender, db_path=db_path)
            for source_id, voice_name, _ in chunk:
                reg.add_speaker_voice_mapping(key, source_id, voice_name, db_path=db_path)
            counts["shared"] += 1

        for source_id, voice_name, _ in model_specific_slice:
            key = f"solo_{gender}_{_stable_sort_key(source_id, voice_name)[:16]}"
            reg.add_speaker_identity(key, group_type="model_specific", gender=gender, db_path=db_path)
            reg.add_speaker_voice_mapping(key, source_id, voice_name, db_path=db_path)
            counts["model_specific"] += 1

    return counts
