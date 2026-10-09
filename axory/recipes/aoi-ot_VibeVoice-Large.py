"""VibeVoice-Large — hand-written recipe.

The solver got as far as building the isolated venv and installing the right
package, then failed on `ImportError: cannot import name
'VibeVoiceForConditionalGeneration' from 'vibevoice'`. That guess is reasonable
and wrong twice over: the class is named `...GenerationInference`, and it lives
in `vibevoice.modular.modeling_vibevoice_inference` rather than being re-exported
from the top level — `vibevoice/__init__.py` is empty. No amount of reading the
model card fixes that for a generator that has not seen the package layout, so
the import is written down.

Two other things the generic paths cannot know:

  * The prompt is a script, not a sentence. Text has to be prefixed with a
    speaker label (`Speaker 0: ...`) or the processor parses no turns and the
    model emits nothing.
  * `generate()` returns a container; the audio is `.speech_outputs[0]`, and
    `tokenizer=` is a required keyword even though the processor already holds
    it.

Reference audio is passed to the processor as a plain path — it loads and
resamples to 24 kHz itself, so nothing here needs librosa. It is not optional,
despite appearances: `VibeVoiceProcessor.__call__` happily accepts
`voice_samples=None`, and then `generate()` calls `.to()` on the None it
produced. So the absence is caught here, with a sentence that says which input
is missing, rather than three frames deep in the package as an AttributeError.
Callers hold up their end — the pipeline skips languages with no reference
speaker for cloning models, and the solver's probe is given an English clip.
"""
PIP_PACKAGES = ["vibevoice", "torch", "transformers", "soundfile", "numpy", "accelerate"]

# `vibevoice` pins transformers 4.51, which the shared venv cannot have: vLLM,
# SGLang and half the catalog are on 5.x there. Without this flag the solver
# would try the recipe in-process first, the constraints file would refuse the
# downgrade, and the failed install would be read as a stale generated recipe
# and delete this file.
ISOLATED_ENV = True

import os

import soundfile as sf

# The diffusion head's step count. 5 is what the model card uses; it is the
# single biggest lever on speed here and the quality difference above it is not
# audible at 5-second clip lengths.
_DDPM_STEPS = 5

# Classifier-free guidance, from the model card.
_CFG_SCALE = 1.3

_SAMPLE_RATE = 24000

# `generate` runs a padded batch natively (per-item `finished_tags`, per-item
# audio chunks), so a batch of scripts costs little more than one: measured
# ~0.6x realtime single vs several x batched on the Hindi 1.5B checkpoint.
MAX_BATCH = 16

# The recipe protocol's "caller did not say" values, plus the probe's "default"
# for voice_id. Neither is a path to reference audio.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, processor, model):
        self.processor = processor
        self.model = model


def load(hf_model_id: str, device: str):
    import torch
    from vibevoice.modular.modeling_vibevoice_inference import (
        VibeVoiceForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    processor = VibeVoiceProcessor.from_pretrained(hf_model_id)
    # bfloat16 on GPU: this is a 7B backbone plus a diffusion head, and fp32
    # would be ~28 GB of weights for no benefit. CPU has no bf16 matmul worth
    # using, so it gets fp32 and is only ever a fallback.
    on_gpu = str(device).startswith("cuda")
    dtype = torch.bfloat16 if on_gpu else torch.float32
    try:
        model = VibeVoiceForConditionalGenerationInference.from_pretrained(
            hf_model_id, dtype=dtype,
        )
    except TypeError:
        # VibeVoice pins transformers 4.x, where the keyword is `torch_dtype`;
        # it became `dtype` in 5.x. Both spellings, because the isolated venv
        # is rebuilt from the package's own requirements and may move.
        model = VibeVoiceForConditionalGenerationInference.from_pretrained(
            hf_model_id, torch_dtype=dtype,
        )
    model = model.to(device if on_gpu else "cpu").eval()
    model.set_ddpm_inference_steps(_DDPM_STEPS)
    return _Runtime(processor, model)


def _reference(voice_id: str):
    """The reference clip as a path the processor can read, or None."""
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    return candidate if os.path.isfile(candidate) else None


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    import torch

    references = [_reference(v) for v in voice_ids]
    if any(r is None for r in references):
        raise RuntimeError("VibeVoice needs a readable reference clip for every item")
    inputs = runtime.processor(
        text=[f"Speaker 0: {t}" for t in texts],
        voice_samples=[[r] for r in references],
        padding=True, return_tensors="pt", return_attention_mask=True,
    )
    inputs = {
        key: (value.to(runtime.model.device) if hasattr(value, "to") else value)
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        output = runtime.model.generate(
            **inputs, cfg_scale=_CFG_SCALE, tokenizer=runtime.processor.tokenizer,
            show_progress_bar=False,
        )
    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            samples = output.speech_outputs[index]
            samples = samples.detach().float().cpu().numpy().squeeze()
            if samples.size < _SAMPLE_RATE // 4:
                raise RuntimeError("empty")
            sf.write(out_wav, samples, _SAMPLE_RATE)
            rates.append(_SAMPLE_RATE)
        except Exception:
            rates.append(None)
    if not any(rates):
        raise RuntimeError("VibeVoice wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    # `language` is deliberately unused: VibeVoice takes no language argument
    # and infers from the text. Restricting which languages it is asked to
    # speak is the catalog's job, not the recipe's.
    reference = _reference(voice_id)
    if reference is None:
        raise RuntimeError(
            "VibeVoice needs reference audio to clone; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )
    inputs = runtime.processor(
        text=[f"Speaker 0: {text}"],
        voice_samples=[[reference]],
        return_tensors="pt",
    )
    inputs = {
        key: (value.to(runtime.model.device) if hasattr(value, "to") else value)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        output = runtime.model.generate(
            **inputs, cfg_scale=_CFG_SCALE, tokenizer=runtime.processor.tokenizer,
        )

    samples = output.speech_outputs[0]
    if samples is None:
        raise RuntimeError("VibeVoice returned no speech for this text")
    samples = samples.detach().float().cpu().numpy().squeeze()
    if samples.size == 0:
        raise RuntimeError("VibeVoice produced an empty waveform")
    sf.write(out_wav, samples, _SAMPLE_RATE)
    return _SAMPLE_RATE
