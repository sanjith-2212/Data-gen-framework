#!/usr/bin/env python
"""Split the Hindi models into concurrent run lanes balanced by GPU time.

    AXORY_PROFILE=hindi .venv/bin/python tools/hindi_lanes.py --fraction 0.4 --lanes 2

Each model's GPU time for this pass is `target_hours x fraction / best_rtf`
(target from the frozen allocation, rtf from the smoke report). Models are
assigned longest-first to the lane with the least work (LPT scheduling), so the
lanes finish at about the same time and the GPU is not left to one lane at the
end. Writes `work/hindi/lanes/lanes.txt` for `scripts/hindi_watchdog.sh`:

    <lane> <lane_total_hours> <model> [<model> ...]

`lane_total_hours` is `fraction x` the lane's planned hours, which
`axory run --total-hours` splits back across the lane's models in plan
proportion — i.e. every model gets `fraction` of its own target.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction", type=float, default=0.4)
    parser.add_argument("--lanes", type=int, default=2)
    args = parser.parse_args()

    from axory.config import settings

    allocation = json.loads((settings.config_dir / "allocation.json").read_text("utf-8"))
    report = {m["slug"]: m for m in json.loads(
        (settings.config_dir / "smoke_report.json").read_text("utf-8"))["models"]}
    jobs = []
    for row in allocation:
        probe = report.get(row["name"])
        if not probe or probe.get("status") != "ok" or not probe.get("best_rtf"):
            print(f"  skipping {row['name']}: not ok in the smoke report")
            continue
        hours = row["target_hours"] * args.fraction
        jobs.append((hours / float(probe["best_rtf"]), hours, row["name"]))

    lanes = [{"gpu": 0.0, "hours": 0.0, "models": []} for _ in range(args.lanes)]
    for gpu, hours, name in sorted(jobs, reverse=True):
        lane = min(lanes, key=lambda l: l["gpu"])
        lane["gpu"] += gpu
        lane["hours"] += hours
        lane["models"].append(name)

    out = settings.work_dir / "lanes" / "lanes.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, lane in enumerate(lanes):
        lines.append(f"lane{i} {lane['hours']:.2f} " + " ".join(lane["models"]))
        print(f"lane{i}: {len(lane['models'])} models, {lane['hours']:.1f} h audio, "
              f"~{lane['gpu']:.1f} h at smoke speed")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"total {sum(l['hours'] for l in lanes):.1f} h -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
