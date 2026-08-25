"""VieNeu-TTS v3 Turbo — Vietnamese/English cloning through the `vieneu` SDK.

The row was catalogued as a NeuTTS-Air finetune and is no longer one: v3 Turbo
is a Qwen3 backbone trained from scratch against OpenMOSS's
`MOSS-Audio-Tokenizer-Nano` codec, with `sea-g2p` in front of it and a 48 kHz
output. What has not changed is that none of it is reachable through `Auto*` —
`AutoModel` would find a `config.json` describing a custom architecture in a
subfolder — so the recipe goes through the published `vieneu` package, which is
the interface the author supports and the one the model card documents.

TWO ENGINES, AND THIS PICKS THE GPU ONE. `Vieneu(backend="auto")` runs ONNX on
CPU and PyTorch on CUDA, and upstream is explicit that for short text the
torch-free CPU path is often the faster of the two — the GPU's advantage is
batching, and a five-second clip is one chunk. The framework hands each worker a
GPU, so that is what gets used here; if the smoke test's parallelism ladder says
otherwise, `backend="onnx"` with `precision="int8"` is a one-line change and
would let this row scale across the 56 cores instead of the two cards.

NO WATERMARK. `infer()` defaults to `apply_watermark=True` and the watermarker
is `perth.PerthImplicitWatermarker` — the same implicit watermark Chatterbox
embeds, except that here it is optional twice over: `_init_watermarker` sets it
to None if `perth` is not importable, and `infer` takes a flag. This corpus
trains and evaluates synthetic-speech detectors, and a watermark deliberately
designed to survive resampling and re-encoding is exactly the shortcut a
detector would learn instead of learning the model. `perth` is left out of the
environment and the flag is passed off as well, so neither the package nor the
argument has to be trusted alone. (Chatterbox's, by contrast, is a hard
dependency of its inference path and could not be removed.)

CLONING, NOT PRESETS. v3 Turbo does ship built-in voices — `voices_v3_turbo.json`
carries a speaker embedding and pre-encoded codes per preset — and they are
tempting as a fallback when a reference clip is missing. They are not used:
the plan draws its speakers from MLAAD so that the reference is recorded in the
metadata, and a silent fall-back to "Phạm Tuyên" would put a name in the ledger
that has nothing to do with the audio. A missing clip is an error.

No reference transcript is needed, which is unusual for this half of the
catalog: cloning goes through an ONNX speaker encoder plus MOSS codes taken from
the audio, and there is no text branch to feed. `denoise=True` is upstream's
default and is kept — it runs a small ONNX denoiser over the reference, which
MLAAD's noisier `real/` tiers can use.

Vietnamese and English, in one model and mixed within a sentence: `sea-g2p`
handles the code-switching, and there is no language argument to pass. The
`style` argument is deprecated upstream and ignored; the reading style comes
from the reference.
"""
# `vieneu --no-deps` and the real imports by hand: the published metadata pulls
# `gradio>=5.49.1` for a web UI this never starts, and `perth` for the watermark
# that must not be applied. Everything below is something the v3 Turbo PyTorch
# path actually imports — `onnxruntime` for the speaker encoder and the
# reference denoiser (both ONNX even on the GPU path), `kaldi-native-fbank` and
# `soxr` for the speaker front-end, `sea-g2p` for phonemisation, `librosa` for
# the reference pre-trim. `transformers` is pinned where upstream pins it:
# "4.57.6 — most stable transformers for the GPU SDK".
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "transformers==4.57.6",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "tokenizers>=0.20",
    "numpy",
    "soundfile",
    "soxr",
    "librosa",
    "kaldi-native-fbank>=1.20",
    "onnxruntime>=1.20.0",
    "sea-g2p>=0.9.0",
    "vieneu==3.3.0 --no-deps",
]

ISOLATED_ENV = True

# `vieneu` declares >=3.10; `sea-g2p` and `kaldi-native-fbank` are compiled and
# publish cp310 wheels.
PYTHON_VERSION = "3.10"

# Everything is imported from the installed package.
SOURCE_CLONES = []


import contextlib
import os
import tempfile

_WEIGHTS_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"

# 48 kHz, set in `V3TurboVieNeuTTS.__init__` and not configurable.
_SAMPLE_RATE = 48000

_SUPPORTED = {"vi", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "vi"

# Upstream asks for 3-8 s. Anything longer is trimmed rather than rejected:
# nothing here conditions on a reference *transcript*, so shortening the clip
# costs a little speaker evidence and breaks no correspondence — unlike the
# ZipVoice-family recipes, where the prompt text and the prompt audio have to
# describe each other. MLAAD's clips run past 12 s often enough that rejecting
# them would thin out whole languages.
_MIN_REF_SEC = 2.0
_MAX_REF_SEC = 8.0

# `infer` defaults, kept. The sampling is deliberately left stochastic —
# temperature 0.8 with top-k 25 is what gives a corpus of clips from one voice
# any variation at all.
_DENOISE = True
_USE_REF_CODES = True
_MAX_CHARS = 256


class _Runtime:
    def __init__(self, tts):
        self.tts = tts
        self.rate = int(getattr(tts, "sample_rate", _SAMPLE_RATE))


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and the speaker
    # encoder's front-end runs on the CPU even here.
    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO
    if repo != _WEIGHTS_REPO:
        # The other candidate on this row, `VieNeu-TTS-0.3B`, is the v1
        # NeuTTS-Air finetune: a different architecture, a different codec and a
        # different SDK path. Loading it here would not be the same model.
        print(f"  [vieneu] {repo} is not the v3 Turbo checkpoint; loading {_WEIGHTS_REPO}")
        repo = _WEIGHTS_REPO

    from vieneu import Vieneu

    # Bare device type: the pool gives each worker its own CUDA_VISIBLE_DEVICES,
    # so the only visible card is index 0, and `_resolve_device` is documented
    # for "auto" | "cpu" | "cuda".
    target = str(device).split(":", 1)[0] or "cuda"

    tts = Vieneu(
        mode="v3turbo",
        backbone_repo=repo,
        device=target,
        # Explicit rather than "auto" so a CPU fallback is a decision and not a
        # surprise: "auto" would quietly switch engines, output format and
        # speed if `torch.cuda.is_available()` ever came back False.
        backend="pytorch" if target == "cuda" else "onnx",
    )

    if getattr(tts, "watermarker", None) is not None:
        # `perth` is deliberately absent from PIP_PACKAGES; if it arrived as
        # somebody's transitive dependency, say so rather than rely on the flag.
        print("  [vieneu] perth is installed — every call passes "
              "apply_watermark=False, but the package should not be here")

    return _Runtime(tts)


@contextlib.contextmanager
def _reference(voice_id: str):
    """Yield a usable reference path, trimming an over-long clip to a temp copy."""
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "VieNeu-TTS is used here as a cloning model — the built-in preset "
            "voices are deliberately not used, see the recipe docstring — and "
            f"voice_id was {voice_id!r}, which is not a readable clip"
        )
    info = sf.info(candidate)
    rate = int(info.samplerate or 0)
    seconds = float(info.frames) / float(rate or 1)
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"VieNeu-TTS needs at least {_MIN_REF_SEC:.0f}s of speaker evidence"
        )
    if seconds <= _MAX_REF_SEC:
        yield candidate
        return

    # Cut on a frame boundary from the head of the clip. The head is where the
    # `.txt` sidecar's speech starts; taking the tail would risk landing in
    # trailing silence.
    samples, _ = sf.read(candidate, frames=int(_MAX_REF_SEC * rate),
                         dtype="float32", always_2d=False)
    handle, trimmed = tempfile.mkstemp(prefix="vieneu_ref_", suffix=".wav")
    os.close(handle)
    try:
        sf.write(trimmed, samples, rate)
        yield trimmed
    finally:
        try:
            os.unlink(trimmed)
        except OSError:
            pass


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
            f"VieNeu-TTS covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("VieNeu-TTS was handed empty text")

    with _reference(voice_id) as clip, torch.inference_mode():
        audio = runtime.tts.infer(
            body,
            ref_audio=clip,
            denoise=_DENOISE,
            use_ref_codes=_USE_REF_CODES,
            max_chars=_MAX_CHARS,
            apply_watermark=False,
        )

    samples = np.asarray(audio, dtype=np.float32).squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size < runtime.rate // 20:
        # `infer` returns an empty array rather than raising when the text
        # normaliser leaves nothing to say.
        raise RuntimeError(
            f"VieNeu-TTS returned {samples.size} samples for {len(body)} characters"
        )
    sf.write(out_wav, samples, runtime.rate)

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("VieNeu-TTS wrote no usable audio")
    return runtime.rate
