"""Piper — hand-written recipe. 74.9 hours across 34 languages.

`rhasspy/piper-voices` is not a model repo, it is a *catalogue*: 174 separate
VITS checkpoints in one tree, indexed by a `voices.json` at the root. There is
nothing at the top level for `transformers` to load, which is why every
automated attempt ended at `ImportError: cannot import name 'PiperModel'` — the
LLM invented a class that has never existed. The real entry point is
`piper.PiperVoice.load(onnx_path, config_path)`, one instance per voice, and the
voice to load depends on the language of the request, so the choice cannot be
made at load time.

So `load()` fetches only the index and `synthesize()` materialises voices lazily,
caching each `PiperVoice` on the runtime. A worker serving one language pays for
one or two ONNX sessions of 20-110 MB; a worker serving all 34 would pay for
about sixty, which is still less than a single mid-sized codec LM.

VOICE DIVERSITY. Piper is a preset-voice model and the framework hands preset
models `voice_id="default"` for every clip, so if this recipe picked one voice
per language the dataset would contain 74.9 hours in 34 voices. It picks two
voices per language instead — the best-quality one and, when it is a different
file, the one with the most speakers — and then a speaker inside that voice.
`en_US-libritts-high` alone carries 904 speakers, `de_DE-mls-medium` 236,
`fr_FR-mls-medium` 125. The choice is a hash of the clip text rather than a
counter or `random`, so it is stable across a resume: re-running a crashed model
picks the same voice for the same sentence instead of quietly changing speaker
halfway through a language.

QUALITY RANKING. `high` is 22.05 kHz, `medium` 22.05 kHz with a smaller
generator, `low` and `x_low` are 16 kHz. Ranked rather than filtered, because
several languages have nothing above `medium` and one (`vi`) has its
65-speaker voice only at `x_low`; refusing those would drop languages the
model genuinely supports.

LANGUAGES THIS MODEL CANNOT DO. The catalogue has no Tamil, Gujarati, Kannada,
Thai, Burmese or Punjabi voice. The plan's language list for Piper was topped
up past its documented set and includes all six; a request for one of them
raises here with a message naming the language, which the runner records as a
per-language skip. `_MISSING_LANGUAGES` is written down so the catalog's
`languages=` tuple can be corrected from a single place.

espeak-ng data ships inside the `piper` package, so there is no system
dependency to install. Chinese needs g2pW and Japanese needs OpenJTalk; both are
declared as extras rather than left to fail at the first zh/ja clip.
"""
PIP_PACKAGES = [
    "piper-tts[zh,ja]",
    "onnxruntime",
    "huggingface-hub",
    "numpy",
    "soundfile",
]

# `piper-tts` pins `onnxruntime<2` and the `zh` extra drags in its own
# `transformers` floor; neither belongs in the shared venv next to vLLM.
ISOLATED_ENV = True

import hashlib
import json
import os
import threading

_REPO_ID = "rhasspy/piper-voices"

# Every Hindi voice in the catalogue (all three are single-speaker, `medium`).
# A `voice_id` naming a catalogue key selects that voice directly, which is how
# the pipeline rotates a preset row through all of a language's voices instead
# of the two `_choose` would pick on its own.
HINDI_VOICES = ["hi_IN-pratham-medium", "hi_IN-priyamvada-medium", "hi_IN-rohan-medium"]
_INDEX_FILE = "voices.json"

# Most voices first, so a language with several gets its best one.
_QUALITY_RANK = {"high": 0, "medium": 1, "low": 2, "x_low": 3}

# How many distinct checkpoints to hold per language. Two is the whole of the
# quality/diversity trade: the best voice, plus the widest one when they differ.
_VOICES_PER_LANGUAGE = 2

# Languages the plan asks Piper for that `voices.json` has no entry for. Kept as
# data so `axory.catalog.models` can be corrected against it.
_MISSING_LANGUAGES = ("ta", "gu", "kn", "th", "my", "pa")

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, index, use_cuda):
        self.index = index                  # language family -> [voice dict, ...]
        self.use_cuda = use_cuda
        self.voices: dict = {}              # voice key -> PiperVoice
        # Two instances of the same model in one process would otherwise race
        # to build the same ONNX session; the pool runs instances in separate
        # processes today, but a recipe should not depend on that.
        self.lock = threading.Lock()


def _download(filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=_REPO_ID, filename=filename,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _build_index(catalogue: dict) -> dict:
    """language family -> the voices we are willing to use, best first.

    Ranked by quality, then by speaker count descending. `_choose` takes the
    head of this list for quality and separately the widest entry for
    diversity, so the ordering has to carry both.
    """
    by_language: dict = {}
    for key, entry in catalogue.items():
        family = str(entry.get("language", {}).get("family") or "").lower()
        if not family:
            continue
        onnx = next(
            (name for name in entry.get("files", {}) if name.endswith(".onnx")), None
        )
        if onnx is None:
            continue
        by_language.setdefault(family, []).append({
            "key": key,
            "onnx": onnx,
            "config": onnx + ".json",
            "quality": str(entry.get("quality") or "medium"),
            "num_speakers": max(1, int(entry.get("num_speakers") or 1)),
        })
    for voices in by_language.values():
        voices.sort(key=lambda v: (
            _QUALITY_RANK.get(v["quality"], 9), -v["num_speakers"], v["key"],
        ))
    return by_language


def load(hf_model_id: str, device: str):
    del hf_model_id  # always the catalogue repo; the checkpoint is per-request

    with open(_download(_INDEX_FILE), "r", encoding="utf-8") as handle:
        catalogue = json.load(handle)
    index = _build_index(catalogue)
    if not index:
        raise RuntimeError(f"{_INDEX_FILE} listed no usable voices")

    use_cuda = False
    if str(device).startswith("cuda"):
        # onnxruntime's CUDA provider needs a cuDNN matched to the wheel, which
        # is not guaranteed in a fresh env. Piper is a small VITS and runs at
        # tens of times real time on one core, so falling back to the CPU costs
        # very little and failing to load costs 74.9 hours.
        try:
            import onnxruntime

            use_cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        except Exception:
            use_cuda = False
        if not use_cuda:
            print("  [piper] no CUDAExecutionProvider; running voices on the CPU")

    return _Runtime(index, use_cuda)


def _choose(runtime, family: str, text: str, voice_id: str = ""):
    """(voice entry, speaker_id) for this clip, stable under a re-run."""
    voices = runtime.index.get(family)
    if not voices:
        raise RuntimeError(
            f"Piper has no voice for language {family!r}"
            + (" (known gap in the catalogue)" if family in _MISSING_LANGUAGES else "")
        )

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    named = next((v for v in voices if v["key"] == (voice_id or "").strip()), None)
    if named is not None:
        speaker_id = (digest >> 32) % named["num_speakers"] if named["num_speakers"] > 1 else None
        return named, speaker_id

    shortlist = [voices[0]]
    widest = max(voices, key=lambda v: v["num_speakers"])
    if widest is not voices[0] and len(shortlist) < _VOICES_PER_LANGUAGE:
        shortlist.append(widest)

    voice = shortlist[digest % len(shortlist)]
    # Second, independent slice of the digest: using the same one would tie the
    # speaker to the voice and halve the effective variety.
    speaker_id = (digest >> 32) % voice["num_speakers"] if voice["num_speakers"] > 1 else None
    return voice, speaker_id


def _voice(runtime, entry):
    key = entry["key"]
    with runtime.lock:
        cached = runtime.voices.get(key)
        if cached is not None:
            return cached

        from piper import PiperVoice

        voice = PiperVoice.load(
            _download(entry["onnx"]),
            config_path=_download(entry["config"]),
            use_cuda=runtime.use_cuda,
        )
        runtime.voices[key] = voice
        return voice


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf
    from piper import SynthesisConfig

    # Piper has no cloning; `voice_id` is either a catalogue voice key (used
    # as-is) or anything else, which falls back to the hashed choice.
    requested = (language or "").strip().lower()
    family = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]

    entry, speaker_id = _choose(runtime, family, text, voice_id)
    voice = _voice(runtime, entry)

    chunks = [
        chunk.audio_float_array
        for chunk in voice.synthesize(text, syn_config=SynthesisConfig(
            speaker_id=speaker_id, normalize_audio=True,
        ))
    ]
    # One chunk per sentence: concatenated, because taking the first would drop
    # everything after the first full stop.
    chunks = [c for c in chunks if c is not None and c.size]
    if not chunks:
        raise RuntimeError(f"Piper produced no audio with {entry['key']}")

    samples = np.concatenate(chunks).astype("float32")
    rate = int(voice.config.sample_rate)
    sf.write(out_wav, samples, rate)
    return rate
