"""ZipVoice — k2-fsa's zero-shot flow-matching TTS, driven through its own CLI.

The Hub repo is two model directories of weights (`zipvoice/` and
`zipvoice_distill/`, each a `model.pt`, a `model.json` and a `tokens.txt`); the
code is the GitHub checkout. There is no `Auto*` binding and no package worth
installing — the PyPI name `zipvoice` is an empty placeholder whose only content
is a `warnings.filterwarnings` call — so this recipe reassembles what
`zipvoice.bin.infer_zipvoice.main()` does and then calls that module's own
`generate_sentence`, which is the part worth having: it chunks on punctuation,
batches the chunks, cross-fades them back together, strips edge silence from the
prompt and adds a 0.2 s tail so the prompt does not leak into the output.

SOURCE_CLONES IS NOT OPTIONAL HERE. `YatharthS/LuxTTS` is a fork of this repo
that kept the top-level package name `zipvoice`, and both checkouts live in
`.cache/git_src`. Undeclared, whichever sorts last wins the import and this row
would quietly load a 4-step distillation with a 48 kHz vocoder instead of the
model it is named after.

THE FLAGSHIP, NOT THE DISTILLATION. `MODEL_DIR` offers `zipvoice` (16 steps,
guidance 1.0) and `zipvoice_distill` (8 steps, guidance 3.0). The sheet's row is
"ZipVoice" and the flagship is what that name means; the distilled variant is
also, for practical purposes, already in the run as LuxTTS's base model, so
taking it here would spend 42.9 hours on a near-duplicate.

THE OUTPUT LEVEL MATCH IS DROPPED, exactly as in the LuxTTS recipe and for the
same reason. `generate_sentence` ends each chunk with

    if prompt_rms < target_rms: wav = wav * prompt_rms / target_rms

so the clone sits at the loudness of its prompt. Every clip here is
peak-normalised downstream and none is ever concatenated with its reference, so
the gain buys nothing — and MLAAD references run quiet enough (0.007 RMS is
ordinary) that the 23 dB cut can push a good clip under
`audio.SILENCE_RMS_FLOOR` and have it thrown away as silence. `rms_norm` is
wrapped so it still *boosts* a quiet prompt to `target_rms` before feature
extraction — which the model does want — but reports the prompt as already at
target, which stops the attenuation branch firing. Nothing about synthesis
changes; a scalar after the vocoder does.

NO TORCHCODEC. `load_prompt_wav` and the final `torchaudio.save` are the two
file-I/O calls on this path, and as of torchaudio 2.9 both are thin wrappers
that raise `ImportError: TorchCodec is required`. Installing torchcodec means
pinning a matched FFmpeg into the venv to decode a WAV that soundfile — already
here — reads directly, so both are replaced instead.

English and Chinese. `EmiliaTokenizer` splits on script rather than guessing
with a language identifier, so mixed text is handled and there is no language
argument to get wrong; anything that is neither logs a warning, contributes no
phonemes, and would reach the flow matcher as a shorter prompt rather than an
error, so the token list is checked before synthesis.

The run is deliberately not seeded. `main()` calls `fix_random_seed(666)`;
`generate_sentence` does not, and a dataset wants the variation.
"""
# Upstream's `requirements.txt`, minus the `--find-links` line the spec
# sanitiser will not pass through. `piper-phonemize` is the compiled espeak
# binding `EmiliaTokenizer.tokenize_EN` needs — icefall hosts 1.4.7 wheels, but
# 1.1.0 on PyPI exposes the same `phonemize_espeak` and has cp310-cp312
# manylinux wheels. `tensorboard` looks like training scaffolding and is not:
# `zipvoice/utils/common.py` imports `SummaryWriter` at module scope and
# `zipvoice.models.zipvoice` imports that module. `soundfile` replaces the
# torchaudio file I/O.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy<2",
    "lhotse",
    "huggingface_hub",
    "safetensors",
    "tensorboard",
    "vocos",
    "pydub",
    "soundfile",
    "cn2an",
    "inflect",
    "jieba",
    "piper-phonemize",
    "pypinyin",
    "tqdm",
    "setuptools<81",
]

ISOLATED_ENV = True

# `piper-phonemize` publishes cp310/cp311/cp312 manylinux wheels and no sdist
# worth building.
PYTHON_VERSION = "3.10"

# Mandatory, not tidiness — see the docstring.
SOURCE_CLONES = ["ZipVoice"]


import os
import sys

_WEIGHTS_REPO = "k2-fsa/ZipVoice"

_REPO_URL = "https://github.com/k2-fsa/ZipVoice.git"
_CLONE_NAME = "ZipVoice"
_CLONE_PROBE = os.path.join("zipvoice", "bin", "infer_zipvoice.py")

# The flagship, not `zipvoice_distill`; see the docstring.
_MODEL_NAME = "zipvoice"

# `main()`'s per-model defaults for the flagship.
_NUM_STEP = 16
_GUIDANCE = 1.0

# CLI defaults, all of them.
_SPEED = 1.0
_T_SHIFT = 0.5
_TARGET_RMS = 0.1
_FEAT_SCALE = 0.1
_MAX_BATCH_DURATION = 100.0
_REMOVE_LONG_SIL = False

_SUPPORTED = {"en", "zh"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# `generate_sentence` sizes its chunks as `(25 - prompt_duration) / token_dur`,
# which goes negative on an absurd prompt. Upstream recommends 1-3 s and warns
# past 10; this corpus's references top out at 11.
_MAX_REF_SEC = 15.0
_MIN_REF_SEC = 1.0

_patched = False


class _Runtime:
    def __init__(self, module, model, vocoder, tokenizer, feature_extractor,
                 device, rate):
        self.module = module
        self.model = model
        self.vocoder = vocoder
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.device = device
        self.rate = int(rate)


class _AudioIO:
    """`torchaudio` with a `save` that does not need torchcodec.

    `generate_sentence` finishes with `torchaudio.save(...)`, reached through
    the module global, so substituting the global is enough and no other
    torchaudio use has to change — `__getattr__` forwards the rest.
    """

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def save(self, path, wav, sample_rate=None, **kwargs):
        import soundfile as sf

        data = wav.detach().cpu().float().numpy()
        if data.ndim == 2:
            # torchaudio takes (channels, frames); soundfile wants (frames, channels).
            data = data.T
        sf.write(path, data, int(sample_rate))


def _load_prompt_wav(path, sampling_rate):
    """`zipvoice.utils.infer.load_prompt_wav` without `torchaudio.load`."""
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(samples.T.copy())
    if rate != sampling_rate:
        wav = AF.resample(wav, rate, sampling_rate)
    return wav


def _git_src() -> str:
    """The directory the framework keeps its source checkouts in."""
    marker = "/git_src/"
    for entry in sys.path:
        if entry and marker in entry:
            return entry[: entry.index(marker) + len(marker) - 1]
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "axory_src")


def _ensure_clone() -> None:
    """Make `zipvoice.bin.infer_zipvoice` importable, cloning if it is not.

    `SOURCE_CLONES` already puts the checkout on the worker's path when it
    exists; this is the cold-start case.
    """
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            return
    dest = os.path.join(_git_src(), _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        import subprocess

        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"  [zipvoice] cloning {_REPO_URL} into {dest}")
        subprocess.run(
            ["git", "clone", "--depth", "1", _REPO_URL, dest],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        raise RuntimeError(f"cloned {_REPO_URL} but {_CLONE_PROBE} is not in {dest}")
    sys.path.insert(0, dest)


def _patch(module) -> None:
    """Replace the torchaudio file I/O and neutralise the output level match."""
    global _patched
    if _patched:
        return
    import torch

    original_rms_norm = module.rms_norm

    def rms_norm(prompt_wav, target_rms):
        normalised, _ = original_rms_norm(prompt_wav, target_rms)
        # Reporting the prompt as already at target is what keeps
        # `if prompt_rms < target_rms` from firing. See the docstring.
        return normalised, torch.tensor(float(target_rms))

    module.rms_norm = rms_norm
    module.load_prompt_wav = _load_prompt_wav
    module.torchaudio = _AudioIO(module.torchaudio)
    _patched = True


def load(hf_model_id: str, device: str):
    import json

    import torch
    from huggingface_hub import hf_hub_download

    # This host SIGFPEs on CPU convolutions at >=128 channels.
    torch.backends.mkldnn.enabled = False

    _ensure_clone()

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO
    if repo != _WEIGHTS_REPO:
        # The three filenames below are laid out `<model-dir>/<file>` inside
        # this specific repo; another id would 404 rather than load anything.
        print(f"  [zipvoice] {repo} was requested; loading {_WEIGHTS_REPO}")
        repo = _WEIGHTS_REPO

    from zipvoice.bin import infer_zipvoice as engine

    if not str(getattr(engine, "HUGGINGFACE_REPO", "")).startswith("k2-fsa/"):
        raise RuntimeError(
            "the `zipvoice` package on this worker's path is not k2-fsa's "
            f"({engine.__file__}); SOURCE_CLONES did not take effect"
        )
    _patch(engine)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    paths = {
        name: hf_hub_download(
            repo, filename=f"{engine.MODEL_DIR[_MODEL_NAME]}/{name}", token=token
        )
        for name in ("model.pt", "model.json", "tokens.txt")
    }

    from zipvoice.models.zipvoice import ZipVoice
    from zipvoice.tokenizer.tokenizer import EmiliaTokenizer
    from zipvoice.utils.checkpoint import load_checkpoint
    from zipvoice.utils.feature import VocosFbank

    tokenizer = EmiliaTokenizer(token_file=paths["tokens.txt"])
    with open(paths["model.json"], "r", encoding="utf-8") as handle:
        config = json.load(handle)

    if config["feature"]["type"] != "vocos":
        raise RuntimeError(
            f"unsupported feature type {config['feature']['type']!r} in model.json"
        )

    model = ZipVoice(
        **config["model"],
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
    )
    load_checkpoint(filename=paths["model.pt"], model=model, strict=True)
    torch_device = torch.device(str(device))
    model = model.to(torch_device).eval()

    # `charactr/vocos-mel-24khz`, ~55 MB, downloaded into the HF cache the disk
    # guard watches.
    vocoder = engine.get_vocoder(None).to(torch_device).eval()

    return _Runtime(
        engine,
        model,
        vocoder,
        tokenizer,
        VocosFbank(),
        torch_device,
        config["feature"]["sampling_rate"],
    )


def _reference(voice_id: str) -> tuple:
    """(clip, transcript). Both, or a clear failure."""
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "ZipVoice is zero-shot cloning only — there are no preset speakers "
            f"— and voice_id was {voice_id!r}, which is not a readable clip"
        )
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            transcript = handle.read().strip()
    except OSError:
        transcript = ""
    if not transcript:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(candidate)}; ZipVoice "
            "conditions on the prompt's tokens and has no way to recover them "
            "from the audio, which is why this row is needs_ref_text"
        )

    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if not _MIN_REF_SEC <= seconds <= _MAX_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"ZipVoice wants {_MIN_REF_SEC:.0f}-{_MAX_REF_SEC:.0f}s "
            "(it sizes its chunks against the prompt's duration)"
        )
    return candidate, transcript


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"ZipVoice covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("ZipVoice was handed empty text")

    clip, transcript = _reference(voice_id)

    # `texts_to_tokens` swallows a tokenisation failure with a warning and
    # returns nothing for the segment, which would reach the flow matcher as a
    # short or empty sequence rather than an exception. Note it rewrites the
    # list it is handed, hence the throwaway copies.
    for label, sample in (("text", body), ("reference transcript", transcript)):
        tokens = runtime.tokenizer.texts_to_tokens([sample])
        if not tokens or not tokens[0]:
            raise RuntimeError(
                f"the Emilia tokenizer produced no tokens for the {label} "
                f"{sample[:60]!r}; it understands English and Chinese"
            )

    with torch.inference_mode():
        runtime.module.generate_sentence(
            save_path=out_wav,
            prompt_text=transcript,
            prompt_wav=clip,
            text=body,
            model=runtime.model,
            vocoder=runtime.vocoder,
            tokenizer=runtime.tokenizer,
            feature_extractor=runtime.feature_extractor,
            device=runtime.device,
            num_step=_NUM_STEP,
            guidance_scale=_GUIDANCE,
            speed=_SPEED,
            t_shift=_T_SHIFT,
            target_rms=_TARGET_RMS,
            feat_scale=_FEAT_SCALE,
            sampling_rate=runtime.rate,
            max_duration=_MAX_BATCH_DURATION,
            remove_long_sil=_REMOVE_LONG_SIL,
        )

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("ZipVoice wrote no usable audio")
    return runtime.rate
