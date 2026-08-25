"""KugelAudio 0 Open — a VibeVoice-shaped AR + diffusion TTS for European languages.

A Qwen2.5-7B decoder that emits one latent per step at 7.5 Hz, a four-layer
DDPM head that turns each step's hidden state into a 64-dim acoustic latent
(20 inference steps, v-prediction, CFG against a bare `<speech_start>` prompt),
and a convolutional acoustic VAE that streams those latents out at 24 kHz.
Microsoft's VibeVoice architecture retrained by Kugelaudio on ~200k hours of
YODAS2 for European languages. MIT, ungated, 18.7 GB of bf16 in four shards.

THE RELEASE IS INCOMPLETE, AND THIS RECIPE FILLS THE GAP RATHER THAN WORKING
AROUND IT. Upstream removed voice cloning from the open code -- `generate` takes
a `voice_cache` dict of pre-encoded latents and nothing else, and the docstrings
say so three times -- and pointed it at three `voices/*.pt` files named in
`voices/voices.json`. None of the three were ever uploaded: `default.pt`,
`warm.pt` and `clear.pt` all 404, as does `preprocessor_config.json`. The Hub
repo is a config, four shards and that dangling registry. Out of the box the
model is therefore not merely single-voice, it is *voiceless*: with no cache the
processor omits the "Voice input:" section entirely and the speaker is whatever
the sampler lands on, which is useless for a corpus that needs a known speaker
per clip.

But the encoder that made those .pt files is still in the checkpoint. The index
carries 276 `model.acoustic_tokenizer.encoder.*` tensors, and upstream's own
`strip_encoders()` exists precisely to delete them at load time to save VRAM.
So this recipe does not call `strip_encoders()`, runs the reference clip through
`acoustic_tokenizer.encode`, and hands the resulting `.mean` back in as
`{"acoustic_mean": ...}` -- exactly the payload `load_voice_cache` would have
produced. Cloning is restored on the supported path, with no reimplementation of
anything: the processor counts the voice tokens off the tensor's time dimension
and `_process_speech_inputs` samples them the way training did (`fix_std` 0.5,
the value in the acoustic tokenizer config).

At 7.5 Hz a 10 s reference is 75 voice tokens, so encoding is cheap; each
distinct reference is encoded once per worker and cached.

THE WATERMARK IS OFF, USING UPSTREAM'S OWN SWITCH. `generate` ends with
`_apply_watermark`, which opens `try: import torchaudio.functional; from
audioseal import AudioSeal / except ImportError: return audio`. `audioseal` is
simply not in `PIP_PACKAGES`, so the fallback returns the audio untouched. This
is the same position taken for every other watermarked model in this catalog:
the corpus is labelled fake at the dataset level and an embedded 16-bit
identifier is a detector's free lunch. `gradio` is dropped for the same reason
every UI dependency is -- there is no browser here.

THE TEXT TOKENIZER COMES FROM Qwen. With no `preprocessor_config.json` the
processor logs a warning and falls back to `Qwen/Qwen2.5-1.5B`, which is
correct despite the size mismatch: the 1.5B and 7B Qwen2.5 models share one
152k-vocab tokenizer, and the four ids the model actually cares about
(151652/3/4 for speech start/end/diffusion, 151643 for eos) are appended
numerically by the processor rather than looked up. Only the prose is tokenized.

NOT ON PyPI. `kugelaudio-open` is a GitHub-only package, so the source is a
`SOURCE_CLONES` checkout and the `src/` layout puts `kugelaudio_open` on the
path. transformers is pinned to what upstream's own lock file resolved; the
modeling code imports `transformers.utils.cached_file` and patches
`modeling_utils.ALL_PARALLEL_STYLES`, neither of which survives the 5.x line.
torch and torchaudio stay bare so `repair_torch_for_host` can swap in a build
with sm_120 kernels.

LANGUAGES are the 23 in the model card's table. There is no language token and
no per-language switch anywhere in the code -- the language lives in the prose
and in the reference clip -- so the list is a guard against being handed a
script the model was never trained on, and the card's own warning applies: only
es, fr, en and de are strongly represented in YODAS2, the rest degrade with
their share of the data.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # What upstream's uv.lock resolved. `cached_file`, `ALL_PARALLEL_STYLES` and
    # `FlashAttentionKwargs` all move or vanish in transformers 5.
    "transformers==4.57.3",
    "accelerate>=1.0.0",
    # The DDPM scheduler config the diffusion head is built from.
    "diffusers>=0.25.0",
    "numpy",
    "scipy",
    "librosa>=0.10.0",
    "soundfile>=0.12.0",
    "tqdm>=4.65.0",
    # Deliberately absent: `audioseal` (watermark) and `gradio` (web UI).
]

ISOLATED_ENV = True

# `requires-python = ">=3.10"`; 3.12 is what the rest of this project builds.
PYTHON_VERSION = "3.12"

SOURCE_CLONES = ["kugelaudio-open"]


import os
import sys

_REPO_URL = "https://github.com/Kugelaudio/kugelaudio-open.git"
_CLONE_NAME = "kugelaudio-open"
_CLONE_PROBE = os.path.join("src", "kugelaudio_open", "models", "kugelaudio_inference.py")

_DEFAULT_REPO = "kugelaudio/kugelaudio-0-open"

# `AudioProcessor.sampling_rate`, and what `_apply_watermark` and the acoustic
# tokenizer both hardcode.
_SAMPLE_RATE = 24000

# The model card's table, which lists 23 rows under a heading that says 24.
_SUPPORTED = {
    "en", "de", "fr", "es", "it", "pt", "nl", "pl", "ru", "uk", "cs", "ro",
    "hu", "sv", "da", "fi", "no", "el", "bg", "sk", "hr", "sr", "tr",
}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# The acoustic tokenizer compresses 3200:1, so a second of reference is 7.5
# tokens. Under 2 s there is not enough of the speaker to copy; the ceiling is
# this project's, to keep the prompt short -- voice tokens sit in front of every
# generated step's attention.
_MIN_REF_SEC = 2.0
_MAX_REF_SEC = 20.0

# Upstream's CLI default, and the value the samples on the card were made with.
_CFG_SCALE = 3.0

# 7.5 latents a second, so this is about four and a half minutes of audio -- far
# beyond the 11 s cap this corpus imposes. It is a runaway guard, not a target;
# the loop stops at the model's eos.
_MAX_NEW_TOKENS = 2048


class _Runtime:
    def __init__(self, model, processor, rate):
        self.model = model
        self.processor = processor
        self.rate = rate
        # reference wav path -> {"acoustic_mean": cpu tensor}
        self.voices: dict = {}


def _git_src() -> str:
    """The directory `source_clone_dirs` checks clones out into."""
    for entry in sys.path:
        marker = f"{os.sep}git_src{os.sep}"
        if marker in (entry or ""):
            return entry.split(marker)[0] + marker.rstrip(os.sep)
    return os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                        "axory_src")


def _ensure_clone() -> str:
    """Return the checkout root, cloning it if the framework has not."""
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            root = os.path.abspath(entry)
            break
    else:
        import subprocess

        base = _git_src()
        os.makedirs(base, exist_ok=True)
        root = os.path.join(base, _CLONE_NAME)
        if not os.path.isfile(os.path.join(root, _CLONE_PROBE)):
            print(f"  [kugel] cloning {_REPO_URL}")
            subprocess.check_call(["git", "clone", "--depth", "1", _REPO_URL, root])
        root = os.path.abspath(root)

    # src layout: the package is under `src/`, and `source_clone_dirs` adds that
    # itself when the framework did the cloning. Doing it again is harmless and
    # covers the fallback branch above.
    for entry in (os.path.join(root, "src"), root):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return root


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and the acoustic
    # VAE is nothing but convolutions.
    torch.backends.mkldnn.enabled = False

    _ensure_clone()

    from kugelaudio_open import (
        KugelAudioForConditionalGenerationInference,
        KugelAudioProcessor,
    )

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    on_cpu = str(device).startswith("cpu")
    # The pool gives each worker one visible card, so device 0 is that card.
    target = "cpu" if on_cpu else "cuda:0"
    dtype = torch.float32 if on_cpu else torch.bfloat16

    model = KugelAudioForConditionalGenerationInference.from_pretrained(
        repo, torch_dtype=dtype,
    ).to(target)
    model.eval()
    # NOT `model.model.strip_encoders()`. Every example upstream ships calls it,
    # and it is exactly what makes the open release voiceless: it deletes the
    # acoustic encoder this recipe uses to build a voice cache from a reference
    # clip. It buys back about 1 GB of the 19 GB footprint, which is not worth a
    # corpus with one speaker.

    processor = KugelAudioProcessor.from_pretrained(repo)

    return _Runtime(model, processor, _SAMPLE_RATE)


def _voice_cache(runtime, path: str):
    """Encode a reference clip into the `{"acoustic_mean": ...}` the model wants."""
    import torch

    hit = runtime.voices.get(path)
    if hit is not None:
        return hit

    # Resamples to 24 kHz mono and normalises to -25 dB FS, which is the level
    # the tokenizer was trained at.
    audio = runtime.processor.audio_processor(path, return_tensors="pt")["audio"]
    device = next(runtime.model.parameters()).device
    dtype = next(runtime.model.parameters()).dtype
    with torch.no_grad():
        encoded = runtime.model.acoustic_tokenizer.encode(audio.to(device=device, dtype=dtype))
    # `encode` already permutes to [batch, frames, vae_dim], which is the layout
    # the processor reads `num_voice_tokens` off and `_process_speech_inputs`
    # samples. Kept on CPU: the model moves it, and holding a few dozen of these
    # in VRAM for a long run is pointless.
    mean = encoded.mean.detach().to("cpu")
    if mean.ndim != 3 or mean.shape[1] < 1:
        raise RuntimeError(f"reference encoded to an unusable shape {tuple(mean.shape)}")
    cache = {"acoustic_mean": mean}

    if len(runtime.voices) > 32:
        runtime.voices.pop(next(iter(runtime.voices)))
    runtime.voices[path] = cache
    return cache


def _reference(voice_id: str) -> str:
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            f"KugelAudio needs a reference clip: the three preset voices its "
            f"registry names were never uploaded. voice_id was {voice_id!r}, "
            f"which is not a readable file"
        )
    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"KugelAudio wants at least {_MIN_REF_SEC:.0f}s"
        )
    return candidate


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"KugelAudio covers 23 European languages; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("KugelAudio was handed empty text")

    cache = _voice_cache(runtime, _reference(voice_id))

    inputs = runtime.processor(text=body, voice_cache=cache, return_tensors="pt")
    device = next(runtime.model.parameters()).device
    inputs = {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = runtime.model.generate(
            **inputs,
            cfg_scale=_CFG_SCALE,
            max_new_tokens=_MAX_NEW_TOKENS,
            do_sample=False,
            show_progress=False,
        )

    speech = outputs.speech_outputs[0]
    if speech is None:
        raise RuntimeError(
            "KugelAudio emitted no diffusion steps: the decoder went straight to "
            "eos, which means the prompt never entered the speech section"
        )
    samples = speech.float().detach().cpu().numpy().squeeze()
    if samples.ndim != 1 or samples.size < runtime.rate // 20:
        raise RuntimeError(
            f"KugelAudio returned {getattr(samples, 'size', 0)} samples for "
            f"{len(body)} characters"
        )
    sf.write(out_wav, np.ascontiguousarray(samples, dtype=np.float32), runtime.rate)
    return runtime.rate
