"""Coqui XTTS-v2 — hand-written recipe.

XTTS-v2 is a GPT-2 style autoregressive model over VQ audio tokens with a
HiFiGAN decoder conditioned on a speaker embedding; Hindi (`hi`) is one of its
17 languages. Coqui the company is gone, and the maintained package is the
Idiap fork published as `coqui-tts` (import name still `TTS`).

The high-level `TTS.api.TTS` wrapper downloads from Coqui's own mirror and
asks an interactive licence question; neither is acceptable in a worker, so
the model is built directly from the Hub snapshot (`config.json`,
`model.pth`, `vocab.json`, `speakers_xtts.pth`) with `Xtts.init_from_config` +
`load_checkpoint`.

VOICE. Primarily a cloner: `voice_id` is a reference WAV path and the
conditioning latents (GPT prompt latent + speaker embedding) are computed once
per reference and cached, because that step costs about as much as a short
utterance. The checkpoint also ships 58 studio speakers in
`speakers_xtts.pth`; a `voice_id` naming one of them is honoured, so the same
recipe can serve a preset row. Anything else falls back to the first studio
speaker rather than failing.

No batching: XTTS's `inference` takes one text, and the GPT's KV cache is not
batched in the released code. Throughput comes from instances.
"""
# transformers 5 removed `pytorch_utils.isin_mps_friendly`, which coqui-tts's
# tortoise GPT imports. torch is held at 2.8: from 2.9 coqui-tts refuses to
# import without torchcodec, which needs FFmpeg shared libraries this host does
# not have (no apt). 2.8's PyPI wheels are cu128 and carry sm_120 kernels, and
# its torchaudio still loads WAV through soundfile.
PIP_PACKAGES = [
    "torch==2.8.0", "torchaudio==2.8.0",
    "coqui-tts>=0.27", "transformers>=4.57,<5", "soundfile", "huggingface_hub",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"

import os
import threading

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, speakers, device):
        self.model = model
        self.speakers = speakers          # name -> {gpt_cond_latent, speaker_embedding}
        self.device = device
        self.latents = {}
        self.lock = threading.Lock()


def load(hf_model_id: str, device: str):
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    import torch
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    path = snapshot_download(hf_model_id, allow_patterns=[
        "config.json", "model.pth", "vocab.json", "speakers_xtts.pth", "dvae.pth",
        "mel_stats.pth",
    ])
    config = XttsConfig()
    config.load_json(os.path.join(path, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=path, eval=True,
                          use_deepspeed=False)
    target = "cuda" if str(device).startswith("cuda") else "cpu"
    model.to(target)
    speakers = {}
    manager = getattr(model, "speaker_manager", None)
    if manager is not None and getattr(manager, "speakers", None):
        speakers = dict(manager.speakers)
    return _Runtime(model, speakers, target)


def _latents(runtime, voice_id: str):
    voice = str(voice_id or "")
    if voice in runtime.latents:
        return runtime.latents[voice]
    if os.path.isfile(voice):
        gpt, spk = runtime.model.get_conditioning_latents(
            audio_path=[voice], gpt_cond_len=12, max_ref_length=15,
        )
    else:
        name = voice if voice in runtime.speakers else (
            next(iter(runtime.speakers)) if runtime.speakers else None)
        if name is None:
            raise RuntimeError("XTTS-v2 needs a reference clip and has no studio speakers")
        entry = runtime.speakers[name]
        gpt, spk = entry["gpt_cond_latent"], entry["speaker_embedding"]
        gpt, spk = gpt.to(runtime.device), spk.to(runtime.device)
    with runtime.lock:
        if len(runtime.latents) > 512:
            runtime.latents.clear()
        runtime.latents[voice] = (gpt, spk)
    return gpt, spk


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    lang = (language or "").strip().lower()
    lang = "hi" if lang in _UNSPECIFIED else lang[:2]
    if lang == "zh":
        lang = "zh-cn"
    gpt, spk = _latents(runtime, voice_id)
    with torch.inference_mode():
        out = runtime.model.inference(
            text, lang, gpt, spk,
            temperature=0.7, length_penalty=1.0, repetition_penalty=5.0,
            top_k=50, top_p=0.85, enable_text_splitting=False,
        )
    wav = out["wav"]
    samples = (wav.detach().cpu().numpy() if hasattr(wav, "detach")
               else np.asarray(wav)).astype("float32").squeeze()
    if samples.size < SAMPLE_RATE // 4:
        raise RuntimeError("XTTS-v2 produced no audio")
    sf.write(out_wav, samples, SAMPLE_RATE)
    return SAMPLE_RATE
