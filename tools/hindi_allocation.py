#!/usr/bin/env python
"""Build the Hindi profile's catalog and hour allocation from `config_hindi/models.json`.

    AXORY_PROFILE=hindi .venv/bin/python tools/hindi_allocation.py [--total 1000] [--speed config_hindi/smoke_report.json]

`models.json` is the verified per-model record (repo, voice type, Hindi CER,
measured throughput) written while the recipes were developed. This turns it
into the two files the pipeline reads:

* `catalog_resolved.json` — one entry per usable model, in the shape
  `axory.catalog.resolve.ResolvedModel` writes, plus `voices` for preset models.
* `allocation.json` — target hours per model, consumed by `axory plan`.

Hours are split by weight, as the operator asked: more to Hindi-native models,
more to models with more voices.

    weight = native x voices x gap x quality

    native   1.5 for a model built for Hindi/Indic, 1.0 for a multilingual one
    voices   clone 1.6 | >=10 presets 1.3 | prompt-described 1.2 | 4-9 1.0 |
             2-3 0.7 | single 0.45
    gap      0.6 when the bucket already holds ~1,000+ Hindi clips of it
             (hindi_generators_gap_draft.md); 1.0 otherwise
    quality  1.0 at CER < 0.15, 0.7 below 0.3, 0.35 above

Each model then gets `total x weight / sum(weight)`, clamped to [MIN_H, MAX_H]
and renormalised. With `--speed` (the smoke report), a model's hours are also
capped so it cannot take more than `--max-gpu-share` of the whole run's GPU
time; the excess is redistributed to the rest.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MIN_H = 4.0
MAX_H = 60.0

# Built for Hindi / Indic languages (as opposed to multilingual with Hindi).
NATIVE = {
    "F5-Hindi-24KHz", "Sooktam-2", "Indic-Mio", "IndicF5", "DhVaani-0.5", "Svara-TTS-v1",
    "Veena", "snorTTS-Indic", "Orpheus-TTS", "Indri-TTS-350M", "Indri-TTS-124M",
    "Vyom-TTS-Hindi-3B", "Indic-Speak", "Indic-Parler-TTS", "Goonj-Kokoro", "SYSPIN-VITS",
    "AI4Bharat-IndicTTS", "Thiva-Indic", "Rumik-OSS-1", "Chatterbox-Multilingual-hi",
    "VibeVoice-Hindi-1.5B", "MMS-TTS", "Piper",
}
# Already ~1,000+ Hindi clips in the bucket (gap draft, section A).
COVERED = {"XTTS-v2", "IndicF5", "Veena", "Indri-TTS-350M", "Indri-TTS-124M", "Bark"}


def voices_factor(m: dict) -> float:
    kind = m.get("voice")
    n = len(m.get("voices") or [])
    if kind == "clone":
        return 1.6
    if kind == "prompt":
        return 1.2 if n >= 4 else 1.0
    if n >= 10:
        return 1.3
    if n >= 4:
        return 1.0
    if n >= 2:
        return 0.7
    return 0.45


def quality_factor(m: dict) -> float:
    cer = m.get("hindi_cer")
    if cer is None:
        return 0.8  # verified by smoke, not measured yet
    cer = float(cer)
    return 1.0 if cer < 0.15 else 0.7 if cer < 0.3 else 0.35


def _num(*values) -> float:
    for value in values:
        try:
            if value is not None and float(value) > 0:
                return float(value)
        except (TypeError, ValueError):
            continue
    return 1.0


def weight(m: dict) -> float:
    return ((1.5 if m["slug"] in NATIVE else 1.0) * voices_factor(m)
            * (0.6 if m["slug"] in COVERED else 1.0) * quality_factor(m))


def split(total: float, weights: dict[str, float], caps: dict[str, float]) -> dict[str, float]:
    """Proportional split with per-model [MIN_H, cap] bounds, water-filling."""
    hours: dict[str, float] = {}
    free = dict(weights)
    budget = total
    while free:
        scale = budget / sum(free.values())
        pinned = {}
        for slug, w in free.items():
            h = w * scale
            hi = min(MAX_H, caps.get(slug, MAX_H))
            if h > hi:
                pinned[slug] = hi
            elif h < MIN_H:
                pinned[slug] = MIN_H
        if not pinned:
            hours.update({s: w * scale for s, w in free.items()})
            break
        for slug, h in pinned.items():
            hours[slug] = h
            budget -= h
            del free[slug]
    return hours


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total", type=float, default=1000.0)
    parser.add_argument("--speed", default="", help="smoke_report.json for GPU-time caps")
    parser.add_argument("--max-gpu-share", type=float, default=0.10,
                        help="largest fraction of total GPU hours one model may take")
    args = parser.parse_args()

    from axory.config import settings

    models = json.loads((settings.config_dir / "models.json").read_text(encoding="utf-8"))
    usable = [m for m in models if m.get("status") in ("ok", "smoke")]

    speeds: dict[str, float] = {}
    if args.speed:
        report = json.loads(Path(args.speed).read_text(encoding="utf-8"))
        for row in report.get("models", []):
            if row.get("status") == "ok" and row.get("best_rtf"):
                speeds[row["slug"]] = float(row["best_rtf"])
        usable = [m for m in usable if m["slug"] in speeds]

    weights = {m["slug"]: weight(m) for m in usable}
    caps: dict[str, float] = {}
    if speeds:
        # Iterate: GPU-hour caps depend on the total GPU hours, which depend on
        # the split. Three rounds converge for any realistic speed spread.
        for _ in range(3):
            hours = split(args.total, weights, caps)
            gpu_total = sum(h / speeds[s] for s, h in hours.items())
            caps = {s: args.max_gpu_share * gpu_total * speeds[s] for s in hours}
    hours = split(args.total, weights, caps)

    catalog, allocation = [], []
    for index, m in enumerate(usable, 1):
        slug = m["slug"]
        voices = list(m.get("voices") or [])
        catalog.append({
            "name": slug, "slug": slug, "status": "ok", "repo_id": m["repo_id"],
            "engine": m.get("engine") or "unknown",
            "voice": "preset" if m.get("voice") in ("prompt", "single") else m.get("voice", "preset"),
            "needs_ref_text": bool(m.get("needs_ref_text")),
            "languages": ["hi"], "language_source": "curated",
            "voices": {"hi": voices} if voices and m.get("voice") != "clone" else {},
            "license": m.get("license", ""), "note": m.get("notes", "")[:400],
            "reason": "", "checked_at": time.time(),
        })
        allocation.append({
            "index": index, "name": slug, "languages": ["hi"],
            "voice_category": m.get("voice", ""),
            "voice_detail": f"{len(voices)} voices" if voices else m.get("voice", ""),
            "diversity_score": round(weights[slug], 3),
            "speed": speeds.get(slug) or _num(m.get("throughput_x_realtime_batch"),
                                              m.get("throughput_x_realtime_single")),
            "framework": "none", "target_hours": round(hours[slug], 2),
            "gpu_hours": round(hours[slug] / speeds[slug], 2) if slug in speeds else 0,
            "notes": f"cer={m.get('hindi_cer')}",
        })

    (settings.config_dir / "catalog_resolved.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    (settings.config_dir / "allocation.json").write_text(
        json.dumps(allocation, ensure_ascii=False, indent=1), encoding="utf-8")

    for row in sorted(allocation, key=lambda r: -r["target_hours"]):
        print(f"  {row['name']:<28} {row['target_hours']:6.1f} h  w={row['diversity_score']:.2f}"
              + (f"  gpu={row['gpu_hours']:.1f} h" if row["gpu_hours"] else ""))
    print(f"{len(allocation)} models, {sum(r['target_hours'] for r in allocation):.1f} h"
          + (f", {sum(r['gpu_hours'] for r in allocation):.1f} GPU-h" if speeds else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
