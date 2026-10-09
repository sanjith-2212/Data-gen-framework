"""VoxCPM2 — hand-written recipe.

A 2B tokenizer-free diffusion-autoregressive TTS (MiniCPM-4 backbone, AudioVAE
V2) from the `voxcpm` package. Hindi is one of its 30 documented languages and
it needs no language tag: the text alone selects it.

CLONING MODE. VoxCPM2 has three: plain reference ("controllable cloning"),
prompt continuation (`prompt_wav_path` + `prompt_text`), and both together,
which upstream calls "ultimate cloning" and recommends for fidelity. We use
the last whenever the reference has a transcript sidecar, and fall back to the
plain reference otherwise — continuation without the prompt's text would read
the prompt's words into the output.

48 kHz output: AudioVAE V2 super-resolves from a 16 kHz reference, so the
native rate is 48 kHz and the clip is written at that rate.

ISOLATED ENV. `voxcpm` pins its own torch/transformers range and pulls
gradio/modelscope for its demo; keeping it off the shared venv avoids both.
"""
PIP_PACKAGES = [
    "voxcpm",
    "soundfile",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"

import os

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


def _reference_text(path: str) -> str:
    sidecar = os.path.splitext(path)[0] + ".txt"
    if os.path.isfile(sidecar):
        with open(sidecar, encoding="utf-8") as handle:
            return handle.read().strip()
    return ""


class _Runtime:
    def __init__(self, model):
        self.model = model
        self.rate = int(model.tts_model.sample_rate)
        # Building a prompt cache encodes the reference through the AudioVAE.
        # The planner rotates over a fixed set of references per language, so
        # the same few paths come back thousands of times.
        self._prompts = {}

    def prompt(self, voice_id: str):
        kwargs = _kwargs(voice_id)
        if not kwargs:
            return None
        key = str(voice_id)
        if key not in self._prompts:
            self._prompts[key] = self.model.tts_model.build_prompt_cache(
                prompt_text=kwargs.get("prompt_text"),
                prompt_wav_path=kwargs.get("prompt_wav_path"),
                reference_wav_path=kwargs.get("reference_wav_path"),
            )
        return self._prompts[key]


def load(hf_model_id: str, device: str):
    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained(hf_model_id, load_denoiser=False)
    return _Runtime(model)


def _kwargs(voice_id: str) -> dict:
    path = str(voice_id or "").strip()
    if not path or path.lower() in _UNSPECIFIED or not os.path.isfile(path):
        # No usable reference: the model still speaks, in a voice it infers
        # from the text. The pipeline always passes a reference for this row.
        return {}
    text = _reference_text(path)
    if text:
        return {
            "prompt_wav_path": path,
            "prompt_text": text,
            "reference_wav_path": path,
        }
    return {"reference_wav_path": path}


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    import re

    text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    # The same call `VoxCPM.generate` makes, minus rebuilding the prompt cache
    # on every clip. Bad-case retry stays on: it re-rolls a generation whose
    # audio/text ratio says the model ran on past the end of the sentence.
    wav, _, _ = runtime.model.tts_model.generate_with_prompt_cache(
        target_text=text,
        prompt_cache=runtime.prompt(voice_id),
        min_len=2,
        max_len=4096,
        inference_timesteps=10,
        cfg_value=2.0,
        retry_badcase=True,
        retry_badcase_max_times=3,
        retry_badcase_ratio_threshold=6.0,
    )
    samples = wav.squeeze().float().cpu().numpy()
    if samples.size == 0:
        raise RuntimeError("VoxCPM2 produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate
