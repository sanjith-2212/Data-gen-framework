"""Hierarchical per-model sample budgeting, layered on top of balance_planning.py.

Today every model selected into a cell gets an identical flat quota
(`args.samples_per_model`, see jarvis_orchestrator.py). This module lets a model's
*relative importance* — not just whether it was selected at all — influence how much
of a cell's total budget it gets, without changing anything about which models get
selected in the first place (that stays `_language_fit_score`/`_track_record_bonus`'s
job, an orthogonal reliability axis).

Ships dormant: every source with no `importance_tier`/`importance_multiplier` set
resolves to a 1.0x multiplier, which — since `balance_plan` degenerates to an even
split when all weights are equal — reproduces today's flat-quota behavior exactly.
Only sources deliberately tagged (via `config/model_importance_tiers.json` +
`seed_importance_tiers.py`, or a direct `registry.set_source_importance` call) get a
different share.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

from balance_planning import balance_plan

TIER_MULTIPLIERS: Dict[str, float] = {
    "flagship": 1.5,
    "low_latency": 1.25,
    "unique_architecture": 1.25,
    "standard": 1.0,
    "legacy": 0.65,
}

# Newer -> higher. Ordered most-recent-cutoff-first; the first cutoff a source's
# model_release_date is >= wins. A trailing (None, weight) entry is the catch-all
# for anything older than every dated cutoff.
RELEASE_DATE_TIERS: Sequence[tuple] = (
    ("2024-01-01", 1.3),
    ("2021-01-01", 1.0),
    (None, 0.7),
)


def resolve_release_date_weight(source_row) -> float:
    """2025-class architectures shouldn't be weighted the same as 2018-class ones
    for production relevance. NULL/unparseable `model_release_date` -> 1.0
    (neutral, not penalized) — most sources (real-corpus, commercial APIs with
    no Hub release date) have no value here and must not be treated as 'old'."""
    date_str = source_row["model_release_date"] if "model_release_date" in source_row.keys() else None
    if not date_str:
        return 1.0
    date_str = str(date_str)
    for cutoff, weight in RELEASE_DATE_TIERS:
        if cutoff is None or date_str >= cutoff:
            return weight
    return 1.0


def resolve_architecture_weight(source_row, sources_in_cell: Optional[Sequence] = None) -> float:
    """1 / count of sources in this same cell sharing architecture_family —
    diminishing-return, not exclusion: 15 checkpoints of one architecture
    collectively approach 1x a lone checkpoint's budget share instead of 15x.
    NULL/unclassified architecture_family, or no `sources_in_cell` given (e.g. a
    caller outside a per-cell context), -> 1.0 (neutral, never discounted)."""
    if not sources_in_cell:
        return 1.0
    family = source_row["architecture_family"] if "architecture_family" in source_row.keys() else None
    if not family:
        return 1.0
    count = sum(
        1
        for s in sources_in_cell
        if (s["architecture_family"] if "architecture_family" in s.keys() else None) == family
    )
    return 1.0 / count if count > 0 else 1.0


def resolve_importance_multiplier(source_row, sources_in_cell: Optional[Sequence] = None) -> float:
    """`source_row` is a sqlite3.Row (or any mapping) from the `sources` table.
    An explicit `importance_multiplier` always wins over the tier lookup; a source
    with neither set (the default for every pre-existing and newly-discovered
    source) gets tier=1.0 — today's behavior, unchanged. The result is that
    tier multiplier times release-date weight times architecture weight, all
    three defaulting to neutral (1.0) independently, so a source with none of
    importance_tier/model_release_date/architecture_family set is byte-identical
    to today regardless of this function's other inputs.

    `sources_in_cell` (all sources being budgeted together in the current cell,
    for architecture-weight's sibling count) is optional — omit it to skip
    architecture weighting entirely (e.g. call sites outside hierarchical_budget).
    """
    multiplier = source_row["importance_multiplier"] if "importance_multiplier" in source_row.keys() else None
    if multiplier is not None:
        tier_multiplier = max(0.0, float(multiplier))
    else:
        tier = source_row["importance_tier"] if "importance_tier" in source_row.keys() else None
        tier_multiplier = TIER_MULTIPLIERS.get(tier, 1.0) if tier else 1.0
    return (
        tier_multiplier
        * resolve_release_date_weight(source_row)
        * resolve_architecture_weight(source_row, sources_in_cell)
    )


def hierarchical_budget(total: int, sources: Sequence) -> Dict[str, int]:
    """Split `total` samples across `sources` (sqlite3.Row objects with at least
    `source_id`) weighted by each source's importance multiplier (tier x
    release-date x architecture-family weighting — see
    resolve_importance_multiplier).

    Reuses balance_plan() unchanged: source_ids are passed in place of language
    codes, and per-source multipliers become balance_plan's `weights` dict. This is
    a new call site in a new key-space — zero risk to balance_plan's existing
    language callers, since balance_plan has no language-specific logic itself.
    """
    source_ids = [s["source_id"] for s in sources]
    weights = {s["source_id"]: resolve_importance_multiplier(s, sources) for s in sources}
    return balance_plan(total, source_ids, weights=weights)
