"""One-shot: apply config/model_importance_tiers.json's tier assignments to the
registry via registry.set_source_importance().

Idempotent — re-running after editing the config just re-applies the current
file contents; a source_id removed from every tier list gets its tier cleared
back to None (1.0x / standard) rather than left stale. Safe to run independently
on both VMs, since it only ever reads the (git-tracked, identical) config file
and writes to that machine's own local pipeline.db.

Usage: python seed_importance_tiers.py [--config config/model_importance_tiers.json]
"""
from __future__ import annotations

import argparse
import json

import registry as reg
from allocation_planning import TIER_MULTIPLIERS


def apply_tiers(config_path: str, db_path: str = reg.DB_PATH) -> dict[str, int]:
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    tier_for_source: dict[str, str] = {}
    for tier in TIER_MULTIPLIERS:
        if tier == "standard":
            continue  # standard is the implicit default for anything unlisted, never stored as a tier value
        for source_id in config.get(tier, []):
            tier_for_source[source_id] = tier

    counts: dict[str, int] = {tier: 0 for tier in tier_for_source.values()}
    reg.init_db(db_path)
    all_sources = {row["source_id"] for row in reg.list_sources(db_path=db_path)}
    for source_id in all_sources:
        tier = tier_for_source.get(source_id)
        reg.set_source_importance(source_id, tier=tier, db_path=db_path)
        if tier:
            counts[tier] = counts.get(tier, 0) + 1

    unknown = set(tier_for_source) - all_sources
    if unknown:
        print(f"[seed_importance_tiers] warning: {len(unknown)} source_id(s) in config not found in registry: {sorted(unknown)}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/model_importance_tiers.json")
    parser.add_argument("--db-path", default=reg.DB_PATH)
    args = parser.parse_args()

    counts = apply_tiers(args.config, db_path=args.db_path)
    print(f"[seed_importance_tiers] applied tiers from {args.config}: {counts}")
