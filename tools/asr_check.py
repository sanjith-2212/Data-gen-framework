#!/usr/bin/env python
"""Transcribe generated clips with Whisper and report CER against the input text.

    .venv/bin/python tools/asr_check.py /tmp/clip.wav --text "नमस्ते ..." --language hi
    .venv/bin/python tools/asr_check.py a.wav b.wav --text-file texts.txt

"It produced a file" is not "it produced speech in the right language". A
recipe that feeds Hindi text to an English-only frontend returns confident,
well-formed audio that says nothing — the validator's signal checks pass it.
This puts a number on intelligibility so a recipe can be judged without
listening to it: CER under ~0.3 is clearly the right words, 0.3-0.6 is accented
or partly garbled, and above ~0.8 is the wrong language or noise.

Whisper's Hindi output and the source text differ in normalisation (nukta,
chandrabindu, danda, digits), so both sides are normalised before scoring;
the absolute CER is pessimistic, but comparisons between models are fair.
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata

_MODEL = "openai/whisper-large-v3-turbo"


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("़", "")            # nukta: ज़ -> ज
    text = text.replace("ँ", "ं")      # chandrabindu -> anusvara
    text = re.sub(r"[।॥.,!?;:'\"()\[\]{}\-–—|/…]", " ", text)
    return " ".join(text.lower().split())


def cer(ref: str, hyp: str) -> float:
    ref, hyp = normalise(ref).replace(" ", ""), normalise(hyp).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(ref)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--text", default="", help="expected text (same for all files)")
    parser.add_argument("--text-file", default="", help="one expected text per line, per file")
    parser.add_argument("--language", default="hi")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    texts = [args.text] * len(args.audio)
    if args.text_file:
        texts = [l.rstrip("\n") for l in open(args.text_file, encoding="utf-8")]

    import soundfile as sf
    import torch
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition", model=_MODEL, device=args.device,
        torch_dtype=torch.float16 if args.device.startswith("cuda") else torch.float32,
    )
    for path, expected in zip(args.audio, texts):
        info = sf.info(path)
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        out = asr({"raw": samples.mean(axis=1), "sampling_rate": rate}, generate_kwargs={"language": args.language, "task": "transcribe"},
                  return_timestamps=info.duration > 30)
        hyp = out["text"].strip()
        score = cer(expected, hyp) if expected else float("nan")
        print(f"{path}\t{info.duration:.2f}s\t{info.samplerate}Hz\tCER={score:.3f}\n  HYP: {hyp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
