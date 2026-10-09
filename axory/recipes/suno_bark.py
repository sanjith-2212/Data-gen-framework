"""Bark (suno/bark) — hand-written recipe.

Driven through `transformers.BarkModel`, which still ships in the main venv's
transformers, so no isolated env. Bark has no cloning entry point the pipeline
can feed (its "speaker prompts" are pre-computed semantic/coarse/fine token
histories), so it is a preset-voice model: the ten `v2/hi_speaker_N` prompts
are Suno's Hindi voices and `HINDI_VOICES` lists them for the pipeline to rotate.

BATCHING. `BarkModel.generate` takes exactly one speaker prompt per call ("for
now, this model takes only one speaker prompt per batch"), so a batch is split
into one sub-batch per voice, each generated with `return_output_lengths=True`
so the codec decode trims every item to its own length instead of padding it to
the longest. With ten rotating voices a batch of 32 becomes ten sub-batches of
~3; that still beats the single-clip loop, and instance-level parallelism (the
smoke ladder) does the rest.

LANGUAGE. Bark is a GPT over EnCodec tokens trained on multilingual web audio;
it reads Devanagari directly. With a Hindi speaker prompt the accent and the
language both stay Hindi; without one it drifts to English-accented reading,
which is why "default" maps to a Hindi preset rather than to no prompt.
"""
PIP_PACKAGES = ["soundfile"]

import hashlib

import numpy as np
import soundfile as sf

MAX_BATCH = 32

HINDI_VOICES = [f"v2/hi_speaker_{i}" for i in range(10)]

# Bark's own ceiling is ~13-14 s of audio per generation; the pipeline caps
# clips at 11 s of text, so the semantic model's default budget is enough.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown"}


class _Runtime:
    def __init__(self, model, processor, device, rate):
        self.model = model
        self.processor = processor
        self.device = device
        self.rate = rate


def load(hf_model_id: str, device: str):
    import torch
    from transformers import AutoProcessor, BarkModel

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    dtype = torch.float16 if target == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(hf_model_id)
    model = BarkModel.from_pretrained(hf_model_id, torch_dtype=dtype).to(target).eval()
    rate = int(model.generation_config.sample_rate)
    return _Runtime(model, processor, target, rate)


def _voice(voice_id) -> str:
    name = str(voice_id or "").strip()
    return name if name in HINDI_VOICES else HINDI_VOICES[0]


def _check_language(language: str) -> None:
    requested = (language or "").strip().lower()
    if requested not in _UNSPECIFIED and requested[:2] != "hi":
        raise RuntimeError(f"this Bark recipe only serves Hindi, asked for {language!r}")


def _generate(runtime, texts, voice):
    import torch

    inputs = runtime.processor(list(texts), voice_preset=voice, return_tensors="pt")
    history = inputs.pop("history_prompt", None)
    if history is not None:
        history = {k: v.to(runtime.device) for k, v in history.items()}
    inputs = {k: v.to(runtime.device) for k, v in inputs.items()}
    digest = hashlib.sha256(("\x00".join(texts) + voice).encode("utf-8")).digest()
    torch.manual_seed(int.from_bytes(digest[:8], "big"))
    with torch.inference_mode():
        audio, lengths = runtime.model.generate(
            **inputs, history_prompt=history, return_output_lengths=True,
            do_sample=True,
        )
    out = []
    for index in range(len(texts)):
        wave = audio[index]
        if lengths is not None:
            wave = wave[: int(lengths[index])]
        out.append(np.asarray(wave.detach().float().cpu().numpy(), dtype="float32").squeeze())
    return out


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    _check_language(language)
    wave = _generate(runtime, [text], _voice(voice_id))[0]
    if wave.size == 0:
        raise RuntimeError("Bark produced no audio for this text")
    sf.write(out_wav, wave, runtime.rate)
    return runtime.rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    for language in languages:
        _check_language(language)
    groups: dict[str, list[int]] = {}
    for index, voice_id in enumerate(voice_ids):
        groups.setdefault(_voice(voice_id), []).append(index)
    rates: list = [None] * len(texts)
    for voice, indices in groups.items():
        waves = _generate(runtime, [texts[i] for i in indices], voice)
        for i, wave in zip(indices, waves):
            if wave.size:
                sf.write(out_wavs[i], wave, runtime.rate)
                rates[i] = runtime.rate
    if not any(rates):
        raise RuntimeError("Bark wrote no audio for any item in the batch")
    return rates
