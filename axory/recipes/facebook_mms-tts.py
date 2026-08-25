"""MMS-TTS — hand-written recipe.

`facebook/mms-tts` is not a model. It is the landing page for Meta's Massively
Multilingual Speech release, and every actual checkpoint lives in its own repo
named by ISO 639-3 code: `facebook/mms-tts-eng`, `facebook/mms-tts-hin`, and so
on. Nothing generic can resolve that — the Auto classes get a repo with no
weights, and an LLM reading the card writes something that loads `mms-tts`
itself and fails. So the mapping is written down.

Each checkpoint is a small VITS, roughly 140 MB, so one per language is cheap
and they are loaded lazily and kept. That is also why MMS is worth the effort:
it is the widest language coverage of anything in the catalog, and it runs
comfortably on CPU.

Coverage is 34 of the pipeline's 40 languages. MMS-TTS publishes no checkpoint
for Chinese, Japanese, Italian, Czech, Danish or Norwegian; those raise rather
than being served by a neighbouring language, which would silently poison the
dataset with mislabelled audio. Verified against the Hub, not the paper.

Korean is the one checkpoint that expects romanised input (`is_uroman` in its
tokenizer config). Hangul fed to it straight produces silence, so it is
romanised first, and if `uroman` is not importable Korean fails loudly instead.
"""
PIP_PACKAGES = ["transformers", "torch", "soundfile", "uroman"]

import numpy as np
import soundfile as sf

# ISO 639-1 -> the repo suffix Meta actually published, confirmed to exist by
# fetching each one's tokenizer_config.json.
_REPOS = {
    "en": "eng", "es": "spa", "hi": "hin", "ar": "ara", "fr": "fra",
    "bn": "ben", "pt": "por", "ru": "rus", "id": "ind", "de": "deu",
    "sw": "swh", "mr": "mar", "te": "tel", "tr": "tur", "ta": "tam",
    "vi": "vie", "ko": "kor", "gu": "guj", "pl": "pol", "uk": "ukr",
    "kn": "kan", "ml": "mal", "th": "tha", "my": "mya", "nl": "nld",
    "pa": "pan", "ro": "ron", "el": "ell", "hu": "hun", "sv": "swe",
    "he": "heb", "fi": "fin", "fa": "fas",
    # Urdu ships in three scripts; Nastaliq/Arabic is the one the corpus uses.
    "ur": "urd-script_arabic",
}

# Checkpoints whose tokenizer sets `is_uroman`: the text must be romanised
# before tokenising. Only Korean, of the set above.
_UROMAN = {"ko"}

# The contract's "caller did not say" sentinels, per the recipe protocol. A
# real ISO code MMS has no checkpoint for still raises.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown"}


class _Runtime:
    def __init__(self, device):
        self.device = device
        self.models = {}
        self._uroman = None

    def voice(self, code):
        """Load (and keep) the VITS checkpoint for one language."""
        from transformers import AutoTokenizer, VitsModel

        if code not in self.models:
            repo = f"facebook/mms-tts-{_REPOS[code]}"
            model = VitsModel.from_pretrained(repo).eval().to(self.device)
            tokenizer = AutoTokenizer.from_pretrained(repo)
            self.models[code] = (model, tokenizer)
        return self.models[code]

    def romanise(self, text):
        import uroman

        if self._uroman is None:
            self._uroman = uroman.Uroman()
        return self._uroman.romanize_string(text)


def load(hf_model_id: str, device: str):
    # `hf_model_id` is the landing repo and is deliberately unused; the real
    # checkpoint depends on the language of each request.
    runtime = _Runtime("cuda" if str(device).startswith("cuda") else "cpu")
    # Eager English load, so a broken transformers install fails here rather
    # than in the middle of a batch.
    runtime.voice("en")
    return runtime


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested[:2]
    if code not in _REPOS:
        raise RuntimeError(f"MMS-TTS publishes no checkpoint for language {language!r}")

    model, tokenizer = runtime.voice(code)
    prepared = runtime.romanise(text) if code in _UROMAN else text
    inputs = tokenizer(prepared, return_tensors="pt").to(runtime.device)
    with torch.inference_mode():
        waveform = model(**inputs).waveform

    samples = np.asarray(waveform.squeeze().float().cpu().numpy(), dtype="float32")
    if samples.size == 0:
        raise RuntimeError("MMS-TTS produced no audio for this text")
    rate = int(model.config.sampling_rate)
    sf.write(out_wav, samples, rate)
    return rate
