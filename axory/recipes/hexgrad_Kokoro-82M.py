"""Kokoro-82M — hand-written recipe.

Kokoro ships no `model_type` in config.json, so neither `transformers.pipeline`
nor the Auto* classes can touch it; it is driven exclusively through the
`kokoro` package's own `KPipeline`. One pipeline per language code, built lazily
and cached, because constructing a KPipeline pulls a language-specific
grapheme-to-phoneme backend and doing that per clip would dominate runtime.

Kokoro's `lang_code` is a single letter, not an ISO code, and each language has
its own voice pack — passing an American-English voice to the Mandarin pipeline
produces confident nonsense rather than an error, so an unmapped language is
refused outright.

One exception: the solver probes a freshly loaded recipe by calling
`synthesize(..., language="Auto")`, the documented default of the recipe
contract. "Auto" is a sentinel meaning "caller did not say", not a claim about
content, so it resolves to English instead of raising — otherwise a perfectly
good recipe fails its own probe and the model is declared unresolvable.
"""
# `misaki[en]` alone covers only the Latin-script languages: the Japanese G2P
# needs `pyopenjtalk` and the Chinese one `ordered_set`, both of which arrive
# through misaki's own extras. Without them `_LANGUAGES` promises eight
# languages and delivers six, failing at synthesis with a bare ImportError —
# which is how ja and zh failed in the first per-language coverage pass.
PIP_PACKAGES = ["kokoro>=0.9.2", "soundfile", "misaki[en,ja,zh]"]

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000

# ISO 639-1 -> (kokoro lang_code, default voice). Only the eight languages
# Kokoro actually documents; anything else must not be faked.
_LANGUAGES = {
    "en": ("a", "af_heart"),
    "es": ("e", "ef_dora"),
    "fr": ("f", "ff_siwis"),
    "hi": ("h", "hf_alpha"),
    "it": ("i", "if_sara"),
    "ja": ("j", "jf_alpha"),
    "pt": ("p", "pf_dora"),
    "zh": ("z", "zf_xiaobei"),
}

# Every Hindi voice pack Kokoro v1.0 ships (two female, two male). The pipeline
# rotates `voice_id` through these for the Hindi run; any other `voice_id` that
# does not start with the language's lang_code falls back to the default above.
HINDI_VOICES = ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]

# Values the recipe contract uses to mean "unspecified". These fall back to
# English; a real ISO code Kokoro cannot speak still raises.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown"}


class _Runtime:
    def __init__(self, device):
        self.device = device
        self.pipelines = {}

    def pipeline(self, lang_code):
        from kokoro import KPipeline

        if lang_code not in self.pipelines:
            self.pipelines[lang_code] = KPipeline(
                lang_code=lang_code, device=self.device
            )
        return self.pipelines[lang_code]


def load(hf_model_id: str, device: str):
    runtime = _Runtime("cuda" if str(device).startswith("cuda") else "cpu")
    # Build the English pipeline eagerly so a broken install fails at load time,
    # where the pool can retire the instance, rather than mid-batch.
    runtime.pipeline("a")
    return runtime


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested[:2]
    if code not in _LANGUAGES:
        raise RuntimeError(f"Kokoro does not support language {language!r}")
    lang_code, default_voice = _LANGUAGES[code]

    # `voice_id` carries a reference-clip path for cloning models; Kokoro has
    # preset voices only, so anything that is not a known pack name is ignored.
    voice = voice_id if str(voice_id).startswith(lang_code) else default_voice

    chunks = [
        audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        for _, _, audio in runtime.pipeline(lang_code)(text, voice=voice)
    ]
    if not chunks:
        raise RuntimeError("Kokoro produced no audio for this text")

    samples = np.concatenate(chunks).astype("float32")
    sf.write(out_wav, samples, SAMPLE_RATE)
    return SAMPLE_RATE
