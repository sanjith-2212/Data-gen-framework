"""MOSS-TTS v1.5 — hand-written recipe.

An 8B delay-pattern codec LM (Qwen3-8B backbone, 32 RVQ levels from
`OpenMOSS-Team/MOSS-Audio-Tokenizer`, 24 kHz). Everything loads through the
repo's `trust_remote_code` files; the GitHub package the README installs only
adds demos and fine-tuning, so it is not needed here.

LANGUAGE TAG. v1.5's headline change over 1.0 is language-tagged prompts:
without a tag some languages regress, with one almost all improve. Hindi is one
of the eleven languages v1.5 added, so the tag is always sent.

REFERENCE. Cloning takes the reference as audio codes inside the user turn —
no transcript is needed or used. The processor's own path loader goes through
`torchaudio.load`, which on torchaudio >= 2.9 requires torchcodec and FFmpeg
shared libraries this host does not have; references are therefore read with
soundfile and encoded through `encode_audios_from_wav`, then cached per path
because the planner reuses a fixed set of references thousands of times.

BATCHING. `processor(list_of_conversations)` left-pads and `model.generate`
runs the batch to completion with per-row stop flags, so a batch is one padded
decode — the natural fast path for an 8B autoregressive model.
"""
PIP_PACKAGES = [
    "transformers==5.0.0",
    "torch",
    "torchaudio",
    "accelerate",
    "einops",
    "soundfile",
    "numpy",
    "safetensors",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"

MAX_BATCH = 16

import os

_LANGUAGE_NAMES = {
    "hi": "Hindi", "en": "English", "zh": "Chinese", "ar": "Arabic",
    "fr": "French", "de": "German", "es": "Spanish", "ja": "Japanese",
    "ko": "Korean", "ru": "Russian", "pt": "Portuguese", "it": "Italian",
}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# 12.5 audio frames per second plus the 31-step delay tail; 11 s is the
# planner's hard ceiling, so 30 s of headroom only bounds a runaway sample.
_MAX_NEW_TOKENS = 12 * 30 + 40


class _Runtime:
    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device
        self.rate = int(processor.model_config.sampling_rate)
        self._codes = {}

    def reference_codes(self, path: str):
        if path not in self._codes:
            import soundfile as sf
            import torch

            samples, rate = sf.read(path, dtype="float32", always_2d=True)
            wav = torch.from_numpy(samples.T.copy())  # (channels, T)
            self._codes[path] = self.processor.encode_audios_from_wav([wav], int(rate))[0]
        return self._codes[path]


def load(hf_model_id: str, device: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    # Upstream's own advice: the cuDNN SDPA backend is broken for this model.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    target = device if str(device).startswith("cuda") else "cpu"
    dtype = torch.bfloat16 if target != "cpu" else torch.float32
    processor = AutoProcessor.from_pretrained(hf_model_id, trust_remote_code=True)
    processor.audio_tokenizer = processor.audio_tokenizer.to(target)
    model = AutoModel.from_pretrained(
        hf_model_id, trust_remote_code=True,
        attn_implementation="sdpa" if target != "cpu" else "eager",
        torch_dtype=dtype,
    ).to(target)
    model.eval()
    return _Runtime(model, processor, target)


def _language(language: str) -> str:
    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = "hi"
    return _LANGUAGE_NAMES.get(code[:2], "Hindi")


def _message(runtime, text: str, voice_id: str, language: str):
    path = str(voice_id or "").strip()
    reference = None
    if path and path.lower() not in _UNSPECIFIED and os.path.isfile(path):
        reference = [runtime.reference_codes(path)]
    return [runtime.processor.build_user_message(
        text=text, reference=reference, language=_language(language),
    )]


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    import numpy as np
    import soundfile as sf
    import torch

    conversations = [
        _message(runtime, t, v, l) for t, v, l in zip(texts, voice_ids, languages)
    ]
    with torch.no_grad():
        batch = runtime.processor(conversations, mode="generation")
        outputs = runtime.model.generate(
            input_ids=batch["input_ids"].to(runtime.device),
            attention_mask=batch["attention_mask"].to(runtime.device),
            max_new_tokens=_MAX_NEW_TOKENS,
        )
        messages = runtime.processor.decode(outputs)

    rates = []
    for message, out_wav in zip(messages, out_wavs):
        if message is None or not message.audio_codes_list:
            rates.append(None)
            continue
        audio = torch.cat([a.reshape(-1).float().cpu() for a in message.audio_codes_list])
        samples = audio.numpy().astype(np.float32)
        if samples.size == 0:
            rates.append(None)
            continue
        sf.write(out_wav, samples, runtime.rate)
        rates.append(runtime.rate)
    if not any(rates):
        raise RuntimeError("MOSS-TTS-v1.5 produced no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [voice_id], [language])[0]
    if rate is None:
        raise RuntimeError("MOSS-TTS-v1.5 produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(runtime, list(texts), list(out_wavs), list(voice_ids), list(languages))
