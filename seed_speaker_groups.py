"""One-shot: run speaker_planning.assign_speaker_groups() against the current
registry, so future job planning can look up a cross-model speaker_key for
each (source_id, voice_name) it assigns.

Idempotent (registry.add_speaker_identity/add_speaker_voice_mapping are both
INSERT OR IGNORE) — safe to re-run after a new source is discovered; it only
adds identities for genuinely new voices, never reassigns or duplicates
existing ones.

Must be run independently on each VM (each has its own local pipeline.db) —
determinism (see speaker_planning._stable_sort_key) means both VMs derive the
identical grouping from the identical set of known sources with no
coordination needed, but if the two VMs currently know about different sets of
sources (e.g. one has discovered a model the other hasn't yet), their
speaker_key assignments for THAT source may differ until both have converged
on the same source list. Spot-check by running on both and diffing output.

Usage: python seed_speaker_groups.py [--ratios 0.25,0.75] [--shared-group-size 4]
"""
from __future__ import annotations

import argparse

import registry as reg
from speaker_planning import assign_speaker_groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratios", default="0.25,0.75",
        help="shared,model_specific fractions of each gender bucket's voice slots",
    )
    parser.add_argument("--shared-group-size", type=int, default=4)
    parser.add_argument("--db-path", default=reg.DB_PATH)
    args = parser.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    if len(ratios) != 2:
        raise SystemExit("--ratios must have exactly 2 comma-separated values")

    reg.init_db(args.db_path)
    counts = assign_speaker_groups(
        ratios=ratios, shared_group_size=args.shared_group_size, db_path=args.db_path
    )
    print(f"[seed_speaker_groups] speaker identities created: {counts}")
