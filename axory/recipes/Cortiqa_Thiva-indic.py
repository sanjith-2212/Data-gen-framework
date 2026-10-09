"""Thiva-indic (Cortiqa) — hand-written recipe.

An FP16 re-release of AI4Bharat's Indic Parler-TTS (Apache-2.0; "built upon and
optimized from ai4bharat/indic-parler-tts"): a Parler-TTS encoder-decoder over a
44.1 kHz DAC codec, with the voice described in an English caption. The repo
ships its own caption tokenizer under `desc_tokenizer/` (flan-t5), so nothing is
fetched from the base model's repo — which matters, because that one is gated.

ISOLATED ENV for the same reason as the Parler-Large recipe: `parler-tts` pins
`transformers<=4.46.1` and calls the pre-4.47 cache API.

VOICES. Indic Parler's card names four consistent Hindi speakers (Rohit, Divya,
Aman, Rani); those are `HINDI_VOICES`. Gender-only captions ("A female speaker
...", which make Parler sample a fresh voice each time) were tried and dropped:
Whisper CER 0.29 mean against 0.07 for the named speakers — the unnamed voices
mumble. The rest of each caption — pace, pitch, expressivity, recording — is
chosen deterministically from (voice, text), so a resume regenerates the same
caption.

BATCHING. Real padded `generate()` over a batch. Outputs are trimmed to each
item's own length via `audios_length` when the installed parler-tts reports it,
and otherwise by trailing-silence trimming, so short clips in a batch do not
inherit the longest clip's padding.
"""
PIP_PACKAGES = [
    "git+https://github.com/huggingface/parler-tts.git",
    "torch",
    "soundfile",
    "numpy<2",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.11"
SOURCE_CLONES: list = []

import hashlib

import numpy as np
import soundfile as sf

MAX_BATCH = 32
# ~86 DAC frames per second; clips are capped at 11 s by the pipeline.
_MAX_NEW_TOKENS = 1300

HINDI_VOICES = ["Rohit", "Divya", "Aman", "Rani"]

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

_EXPRESSIVITY = ("a monotone", "a slightly expressive", "an expressive and animated")
_PACE = ("slightly slow", "moderate", "slightly fast", "fast")
_PITCH = ("low", "moderate", "slightly high")
# Clean recording conditions only. Captions asking for distance or background
# noise were tried and pushed Whisper CER from ~0.07 to 0.3-0.4 — the model
# trades intelligibility for the requested degradation, and channel effects are
# better added by augmentation later than baked into a generator's output.
_RECORDING = (
    "The recording is of very high quality, with the speaker's voice sounding "
    "clear and very close up.",
    "The recording has a very close sound with almost no background noise.",
)


def _description(voice: str, text: str) -> str:
    digest = hashlib.sha256(f"{voice}\x00{text}".encode("utf-8")).digest()
    expressivity = _EXPRESSIVITY[digest[0] % len(_EXPRESSIVITY)]
    pace = _PACE[digest[1] % len(_PACE)]
    pitch = _PITCH[digest[2] % len(_PITCH)]
    recording = _RECORDING[digest[3] % len(_RECORDING)]
    who = f"{voice} speaks"
    return (
        f"{who} with {expressivity} tone at a {pace} pace and a {pitch} pitch. "
        f"{recording}"
    )


class _Runtime:
    def __init__(self, model, tokenizer, description_tokenizer, device, rate):
        self.model = model
        self.tokenizer = tokenizer
        self.description_tokenizer = description_tokenizer
        self.device = device
        self.rate = rate


def load(hf_model_id: str, device: str):
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    dtype = torch.float16 if target == "cuda" else torch.float32
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        hf_model_id, torch_dtype=dtype,
    ).to(target).eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    description_tokenizer = AutoTokenizer.from_pretrained(
        hf_model_id, subfolder="desc_tokenizer",
    )
    for tok in (tokenizer, description_tokenizer):
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
    return _Runtime(model, tokenizer, description_tokenizer, target,
                    int(model.config.sampling_rate))


def _voice(voice_id) -> str:
    name = str(voice_id or "").strip()
    return name if name in HINDI_VOICES else HINDI_VOICES[0]


def _check_language(language: str) -> None:
    requested = (language or "").strip().lower()
    if requested not in _UNSPECIFIED and requested[:2] != "hi":
        raise RuntimeError(f"this Thiva-indic recipe serves Hindi only, asked for {language!r}")


def _trim_tail(samples: np.ndarray, rate: int) -> np.ndarray:
    """Drop trailing near-silence left by batch padding (keeps 150 ms)."""
    if samples.size == 0:
        return samples
    frame = max(1, int(rate * 0.02))
    usable = samples.size - samples.size % frame
    if usable < frame:
        return samples
    energy = (samples[:usable].reshape(-1, frame) ** 2).mean(axis=1)
    loud = np.nonzero(energy > energy.max() * 10 ** (-45 / 10))[0]
    if loud.size == 0:
        return samples
    end = min(samples.size, (int(loud[-1]) + 1) * frame + int(rate * 0.15))
    return samples[:end]


def _run(runtime, texts, voices, out_wavs) -> list:
    import torch

    descriptions = [_description(v, t) for v, t in zip(voices, texts)]
    described = runtime.description_tokenizer(
        descriptions, return_tensors="pt", padding=True,
    ).to(runtime.device)
    prompted = runtime.tokenizer(texts, return_tensors="pt", padding=True).to(runtime.device)

    digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).digest()
    torch.manual_seed(int.from_bytes(digest[:8], "big"))
    with torch.inference_mode():
        output = runtime.model.generate(
            input_ids=described.input_ids,
            attention_mask=described.attention_mask,
            prompt_input_ids=prompted.input_ids,
            prompt_attention_mask=prompted.attention_mask,
            max_new_tokens=_MAX_NEW_TOKENS,
            do_sample=True,
            return_dict_in_generate=True,
        )
    audios = getattr(output, "sequences", output)
    lengths = getattr(output, "audios_length", None)

    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            wave = audios[index]
            if lengths is not None:
                wave = wave[: int(lengths[index])]
            samples = np.asarray(wave.detach().float().cpu().numpy(), dtype="float32").squeeze()
            if samples.ndim > 1:
                samples = samples[0]
            samples = _trim_tail(samples, runtime.rate)
            if samples.size < runtime.rate // 4:
                raise RuntimeError("empty generation")
            sf.write(out_wav, samples, runtime.rate)
            rates.append(runtime.rate)
        except Exception:
            rates.append(None)
    if not any(rates):
        raise RuntimeError("Thiva-indic wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    _check_language(language)
    rate = _run(runtime, [text], [_voice(voice_id)], [out_wav])[0]
    if rate is None:
        raise RuntimeError("Thiva-indic produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    for language in languages:
        _check_language(language)
    return _run(runtime, list(texts), [_voice(v) for v in voice_ids], list(out_wavs))
