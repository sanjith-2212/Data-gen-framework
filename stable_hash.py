"""Deterministic (not random) hashing shared by every planning module that needs
a reproducible, coordination-free choice across the two independent VMs.

Both machines run their own orchestrator process against their own local
pipeline.db, with no shared memory or locking between them, yet several
planning decisions (which word a model says, which speaker-group a voice lands
in, which speed value a job gets) must come out identically on both VMs for
the same input — otherwise re-planning the same cell on either machine would
compute a different answer than before, either reshuffling an already-settled
assignment or (worse, for job_id-hashing call sites like speed) minting a new
job_id and duplicating work instead of resuming it.

Three call sites each independently hand-rolled the same
`int(hashlib.md5(seed).hexdigest(), 16)` idiom before this module existed
(speaker_planning, transcript_planning's single-word allocation, speed_planning)
— consolidated here so the "why" only needs documenting once.

This module defines no classes.
"""
from __future__ import annotations

import hashlib


def _stable_int(seed: str) -> int:
    return int(hashlib.md5(seed.encode("utf-8")).hexdigest(), 16)


def stable_unit_interval(seed: str) -> float:
    """Deterministic float in [0, 1) for `seed` — for cumulative-bucket draws
    (e.g. picking a value from a weighted histogram)."""
    return (_stable_int(seed) % 1_000_000) / 1_000_000.0


def stable_index(seed: str, n: int) -> int:
    """Deterministic index in [0, n) for `seed` — for picking one item out of
    a fixed-size list (e.g. which word a model is permanently assigned)."""
    if n <= 0:
        raise ValueError("n must be positive")
    return _stable_int(seed) % n


def stable_hex(seed: str) -> str:
    """Full deterministic hex digest for `seed` — for stable sort ordering or
    building a short unique identifier suffix (e.g. speaker_key names)."""
    return hashlib.md5(seed.encode("utf-8")).hexdigest()
