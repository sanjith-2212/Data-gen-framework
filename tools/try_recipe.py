#!/usr/bin/env python
"""Load one curated recipe and synthesise one clip, outside the pipeline.

    .venv/bin/python tools/try_recipe.py yl4579/StyleTTS2-LibriTTS \
        --ref work/refs/en/some_speaker.wav --out /tmp/styletts2.flac

Exists because the only other way to exercise a recipe is `axory resolve
--only MODEL --force`, which builds the whole plan, takes the disk guard and
the recipe LLM with it, and cannot run while another resolve pass is in
flight. This takes the same isolated-env path the solver takes — same venv,
same `tts_env_worker`, same `extra_paths` — and nothing else, so a failure here
is a failure in the recipe rather than in the harness around it.

It writes whatever the recipe writes and then reports the duration, sample
rate and peak level, because "it produced a file" is not the same as "it
produced speech": the recipe this tool was written for replaced StyleTTS2 with
a 440 Hz sine wave and every layer above the validator called that a success.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_DEFAULT_TEXT = (
    "The quick brown fox jumps over the lazy dog while the sun sets behind "
    "the distant hills."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", help="Hub id, e.g. yl4579/StyleTTS2-LibriTTS")
    parser.add_argument("--text", default=_DEFAULT_TEXT)
    parser.add_argument("--ref", default="", help="reference clip for cloning models")
    parser.add_argument("--language", default="en")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="", help="defaults to /tmp/<slug>.wav")
    parser.add_argument("--recipe", default="",
                        help="a recipe file to use instead of the curated one")
    args = parser.parse_args()

    from axory.config import load_environment

    load_environment()

    import hf_tts_solver
    from axory import recipes

    for restored in recipes.sync_once():
        print(f"restored curated recipe {restored}")

    # The isolated path runs `probe_synthesize` before it hands the runtime
    # back, and a cloning model's probe fails without a reference clip. Same
    # channel the pipeline uses, for the same reason: the probe runs on the far
    # side of a subprocess boundary.
    if args.ref:
        os.environ["AXORY_PROBE_VOICE_ID"] = str(Path(args.ref).resolve())

    source_path = Path(args.recipe) if args.recipe else recipes.recipe_for(args.model_id)
    if source_path is None or not source_path.is_file():
        print(f"no curated recipe for {args.model_id}", file=sys.stderr)
        return 2
    print(f"recipe: {source_path}")
    source = source_path.read_text(encoding="utf-8")

    started = time.time()
    resolved = hf_tts_solver._run_recipe_isolated(args.model_id, source, args.device)
    print(f"loaded in {time.time() - started:.1f}s "
          f"(kind={resolved.get('kind')}, sr={resolved.get('sample_rate')})")

    out = Path(args.out or f"/tmp/{args.model_id.replace('/', '_')}.wav")
    started = time.time()
    rate = resolved["synthesize"](
        resolved["runtime"], args.text, str(out),
        voice_id=args.ref or "default", language=args.language,
    )
    elapsed = time.time() - started

    import soundfile as sf

    data, file_rate = sf.read(str(out))
    seconds = len(data) / float(file_rate or 1)
    peak = float(abs(data).max()) if len(data) else 0.0
    rms = float((data.astype("float64") ** 2).mean() ** 0.5) if len(data) else 0.0
    print(f"wrote {out} — {seconds:.2f}s at {file_rate} Hz "
          f"(recipe returned {rate}), peak {peak:.3f}, rms {rms:.4f}, "
          f"synth {elapsed:.1f}s, RTF x{seconds / max(elapsed, 1e-6):.2f}")
    if seconds < 0.5:
        print("WARNING: under half a second of audio", file=sys.stderr)
    if rms < 1e-4:
        print("WARNING: effectively silent", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
