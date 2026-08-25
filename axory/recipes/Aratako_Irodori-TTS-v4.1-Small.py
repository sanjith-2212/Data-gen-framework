"""Irodori-TTS — Japanese rectified-flow DiT over DACVAE latents.

Two catalog rows land here, `Irodori-TTS` and `Irodori-TTS 500M v2/v3`, plus
every checkpoint they list as a fallback. They are one architecture and one
codebase — `github.com/Aratako/Irodori-TTS` — with a shared entry point that
reads the model's shape out of the checkpoint, so a single file serves all of
them and `load()` synthesises with whichever id it was handed. The two rows
stay genuinely distinct in the corpus because they are different weights: the
766M v4.x line with a fine-tuned ModernBERT-ja text encoder, and the 500M v2/v3
line with encoders trained from scratch.

THE HUB REPOS ARE WEIGHTS ONLY — one `model.safetensors`, a README, and (on the
v4 line) a bundled tokenizer. No config.json, no `Auto*` class, no package on
PyPI. `SOURCE_CLONES` brings the repository in, and the recipe drives its
`InferenceRuntime` directly rather than shelling out to `infer.py`.

WHY NOT `pip install git+...`. `pyproject.toml` routes torch and torchaudio
through `download.pytorch.org/whl/cu128` under a uv-only `[tool.uv.sources]`
block. Installing the project would either drag a cu128 build onto an sm_120
host or fail outright; the dependencies are therefore declared here and the
checkout is only put on the path. `dacvae` *is* a `git+` spec — it is a plain
setuptools package with no index pinning, and it brings
`descript-audiotools`, which the codec needs for the -16 dB reference
normalisation that is on by default.

NO WATERMARK, AND NOTHING WAS PATCHED TO GET THERE. Upstream embeds a
SilentCipher watermark in every output. `SilentCipherWatermarker._load_backend`
catches `ImportError` and leaves `ready` False, and `synthesize` only stamps
when `ready`; so simply not installing `silentcipher` disables it on a path
upstream wrote deliberately, with a warning it prints itself. That is why the
`silentcipher @ git+...` line from `requirements.txt` is absent below. A
detection corpus wants the raw generator output.

`torchaudio.load` IS PATCHED, NARROWLY. `inference_runtime._load_audio` and
`save_wav` both call torchaudio and fall back to soundfile on `RuntimeError` —
but torchaudio 2.11 raises `ImportError` for the missing TorchCodec, which
sails straight past that `except`. Rather than install torchcodec (which pins
against a torch this host does not run), `load()` swaps `torchaudio.load` and
`torchaudio.save` for soundfile-backed equivalents. `torchaudio.functional`,
which the codec uses for resampling, is untouched.

CAPTIONS ARE LEFT EMPTY. The model takes an optional Japanese caption
describing the delivery ("a calm adult man, speaking formally"). Writing them
would mean generating text, which this project does not do, and inventing a
fixed caption would collapse the corpus onto one prosody. With no caption the
model takes its delivery from the reference clip, which is the behaviour the
metadata's reference column already describes.

SEEDS ARE DERIVED FROM THE TEXT. Upstream defaults to a fresh random seed per
call. Hashing the text instead means a resume, a retry and a re-run all produce
the same clip — the same reasoning as the preset-voice picks elsewhere in this
catalog — while different lines still get different noise.

ja only. The training data and the ModernBERT-ja encoder are Japanese; the
emoji style-control tokens documented in `EMOJI_ANNOTATIONS.md` are not used,
because scraped transcripts do not carry them.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # v4 loads a fine-tuned ModernBERT-ja backbone through `AutoModel`; upstream
    # asks for the 5.x line and the config classes it reads are 5.x-shaped.
    "transformers>=5.12.1,<6",
    "huggingface_hub>=0.34.0",
    "safetensors>=0.7.0",
    # The 500M line's from-scratch encoders use a sentencepiece tokenizer.
    "sentencepiece>=0.1.99,<0.2",
    "peft>=0.18.0",
    "pyyaml>=6.0",
    "soundfile>=0.12.0",
    "einops",
    "numpy",
    "tqdm",
    "numba>=0.57.0",
    "llvmlite>=0.40.0",
    # Brings `descript-audiotools`, which `DACVAECodec._normalize_loudness`
    # imports when `ref_normalize_db` is set (it is, by default, to -16 dB).
    # Bare URL, not `dacvae @ git+...`: `_sanitize_pip_specs` splits on spaces
    # and drops anything whose trailing tokens are not approved installer flags.
    "git+https://github.com/facebookresearch/dacvae",
]

ISOLATED_ENV = True

# `requires-python = ">=3.10"`; 3.11 has wheels for the whole set and matches
# the `.python-version` in the checkout.
PYTHON_VERSION = "3.11"

SOURCE_CLONES = ["Irodori-TTS"]


import hashlib
import os
import sys

_REPO_URL = "https://github.com/Aratako/Irodori-TTS.git"
_CLONE_NAME = "Irodori-TTS"
_CLONE_PROBE = os.path.join("irodori_tts", "inference_runtime.py")

_DEFAULT_REPO = "Aratako/Irodori-TTS-v4.1-Small"

# `Aratako/Semantic-DACVAE-Japanese-32dim` reconstructs at 48 kHz. Read back off
# the codec after load rather than trusted from here.
_SAMPLE_RATE = 48000

_SUPPORTED = {"ja"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "ja"

# Below ~2 s the speaker latent is too short to condition on. The upper bound is
# this project's own: v4 accepts 120 s of reference and the 500M line 30 s, but
# MLAAD clips are seconds long and a longer one only costs encode time.
_MIN_REF_SEC = 2.0
_MAX_REF_SEC = 30.0


class _Runtime:
    def __init__(self, runtime, module, rate, cwd):
        self.rt = runtime
        self.mod = module
        self.rate = rate
        # `load` does not chdir, but the clone is on `sys.path` and upstream
        # resolves nothing relative, so this is only kept for symmetry with the
        # other source-clone recipes and for error messages.
        self.cwd = cwd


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
            return os.path.abspath(entry)

    import subprocess

    base = _git_src()
    os.makedirs(base, exist_ok=True)
    dest = os.path.join(base, _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        print(f"  [irodori] cloning {_REPO_URL}")
        subprocess.check_call(["git", "clone", "--depth", "1", _REPO_URL, dest])
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return os.path.abspath(dest)


def _patch_torchaudio_io() -> None:
    """soundfile behind `torchaudio.load`/`save`.

    torchaudio 2.11 delegates both to TorchCodec and raises `ImportError` when
    it is absent. Upstream's fallbacks only catch `RuntimeError`, so the two
    call sites that read a reference clip and write the output would die before
    reaching them.
    """
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, *args, **kwargs):
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(rate)

    def _save(path, tensor, sample_rate, *args, **kwargs):
        array = np.asarray(tensor.detach().to("cpu", torch.float32).numpy())
        if array.ndim == 2:
            array = array.T if array.shape[0] <= array.shape[1] else array
        sf.write(str(path), array, int(sample_rate))

    torchaudio.load = _load
    torchaudio.save = _save


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels.
    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    root = _ensure_clone()
    _patch_torchaudio_io()

    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        download_hf_checkpoint,
    )

    checkpoint = download_hf_checkpoint(repo)

    target = str(device) if str(device).startswith("cpu") else "cuda:0"
    key = RuntimeKey(
        checkpoint=checkpoint,
        model_device=target,
        # Upstream defaults the codec to CPU so it can be split off a small GPU.
        # There is no reason to here, and the 48 kHz decoder is the second most
        # expensive stage.
        codec_device=target,
        # fp32 both sides: this is a flow-matching sampler taking 40 Euler steps
        # over a continuous latent, and the published benchmarks are fp32.
        model_precision="fp32",
        codec_precision="fp32",
        # `torch.compile` is a per-process cost the pool pays once per worker and
        # a recompile on every new text length. Off, like upstream's default.
        compile_model=False,
    )
    runtime = InferenceRuntime.from_key(key)

    if getattr(runtime, "watermarker", None) is not None and runtime.watermarker.ready:
        print("  [irodori] WARNING: SilentCipher is installed and outputs will be "
              "watermarked — remove it from PIP_PACKAGES")

    rate = int(getattr(runtime.codec, "sample_rate", _SAMPLE_RATE))
    return _Runtime(runtime, sys.modules["irodori_tts.inference_runtime"], rate, root)


def _reference(voice_id: str) -> str:
    """The reference clip's path, checked for length."""
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            f"Irodori-TTS clones from a reference clip; voice_id was {voice_id!r}, "
            "which is not a readable file"
        )
    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"Irodori-TTS wants at least {_MIN_REF_SEC:.0f}s"
        )
    if seconds > _MAX_REF_SEC:
        # Not an upstream limit — the checkpoint's own `max_ref_seconds` already
        # truncates the encoded latent. Refusing here would throw away a usable
        # clip, so it is only reported.
        print(f"  [irodori] reference {os.path.basename(candidate)} is "
              f"{seconds:.1f}s; the checkpoint will truncate it")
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
        raise RuntimeError(f"Irodori-TTS is Japanese only; asked for {language!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("Irodori-TTS was handed empty text")

    reference = _reference(voice_id)

    request = runtime.mod.SamplingRequest(
        text=body,
        # No caption: delivery comes from the reference clip. See the docstring.
        caption=None,
        ref_wav=reference,
        # Reproducible across resumes and retries.
        seed=int.from_bytes(hashlib.sha1(body.encode("utf-8")).digest()[:4], "big"),
    )

    with torch.inference_mode():
        result = runtime.rt.synthesize(request)

    for message in getattr(result, "messages", ()) or ():
        # Includes the "watermark unavailable" line, which is the intended state.
        print(f"  [irodori] {message}")

    samples = np.asarray(
        result.audio.detach().to("cpu", torch.float32).numpy(), dtype=np.float32
    ).squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    rate = int(getattr(result, "sample_rate", runtime.rate) or runtime.rate)
    if samples.size < rate // 20:
        raise RuntimeError(
            f"Irodori-TTS returned {samples.size} samples for {len(body)} characters"
        )

    sf.write(out_wav, samples, rate)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("Irodori-TTS wrote no usable audio")
    return rate
