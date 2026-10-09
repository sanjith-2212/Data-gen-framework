"""KittenTTS 2 — hand-written recipe.

A 1.7B speech LM writing S3 codec tokens, decoded to 24 kHz, from the
`kittenml` package. 47 built-in voices, one of which is named "Hindi" — upstream
reaches non-English languages through the voice, since the voice carries the
accent — plus in-context cloning from a 5-30 s clip.

This row is a cloner: `voice_id` is a reference clip path and the model clones
it. A Hindi reference carries the Hindi accent the same way the built-in
"Hindi" voice does, which is what lets one model contribute many Hindi speakers
rather than one. With no usable reference the built-in "Hindi" voice is used.

The reference transcript is passed from the clip's `.txt` sidecar: without it
upstream loads Whisper inside every worker to transcribe the reference itself.

`normalize=False` always: upstream's normaliser is English-tuned and mangles
numbers and dates in other languages.
"""
PIP_PACKAGES = [
    "kittenml",
    "soundfile",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"

import os

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_LANGUAGE_VOICES = {
    "hi": "Hindi", "ar": "Arabic", "zh": "Chinese", "fr": "French",
    "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
    "es": "Spanish", "en": "Bella",
}


class _Runtime:
    def __init__(self, model):
        self.model = model
        self.rate = int(model.sample_rate)


def load(hf_model_id: str, device: str):
    from kittenml import KittenTTS

    model = KittenTTS(hf_model_id)
    return _Runtime(model)


def _kwargs(runtime, voice_id: str, language: str) -> dict:
    path = str(voice_id or "").strip()
    if path and path.lower() not in _UNSPECIFIED and os.path.isfile(path):
        kwargs = {"reference": path}
        sidecar = os.path.splitext(path)[0] + ".txt"
        if os.path.isfile(sidecar):
            with open(sidecar, encoding="utf-8") as handle:
                text = handle.read().strip()
            if text:
                kwargs["reference_text"] = text
        return kwargs
    if path in getattr(runtime.model, "available_voices", ()):
        return {"voice": path}
    code = (language or "").strip().lower()[:2]
    code = "hi" if code in _UNSPECIFIED or not code else code
    return {"voice": _LANGUAGE_VOICES.get(code, "Hindi")}


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    audio = runtime.model.generate(
        text, normalize=False, **_kwargs(runtime, voice_id, language),
    )
    samples = np.asarray(audio, dtype="float32").squeeze()
    if samples.size == 0:
        raise RuntimeError("KittenTTS 2 produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate
