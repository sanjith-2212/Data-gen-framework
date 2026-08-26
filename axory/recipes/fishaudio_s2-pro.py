"""Fish Audio S2-Pro — hand-written recipe.

`config.json` says `model_type: fish_qwen3_omni`, a name that exists only inside
fish-speech, so the Auto* classes cannot parse it and nothing auto-wired. The
weights are ordinary safetensors, which makes the trap worse rather than better:
`AutoModelForCausalLM` would have been an inch from loading a 7B Qwen and
returning text.

NOT THE SAME MODEL AS S1-MINI, THOUGH THEY SHARED A REPO ID. Until this recipe
existed both Fish rows in the sheet resolved onto `openaudio-s1-mini`, so 144.9
hours would have been one model under two names. This is the larger, newer
checkpoint — 36 layers at dim 2560 against S1-mini's 28 at 1024, with an 83
language card against S1-mini's 13 — and it is slower to match: ~0.3x real time
per instance here against ~1.1x for S1-mini.

`main`, PINNED. `fish_qwen3_omni` only exists after the S2 rewrite, so this row
tracks the current branch while the S1-mini row is pinned to the last commit
before it. Both want `fish_speech` from the same URL, so each keeps its own
checkout directory and each re-checks the revision on every load — a checkout
left at the wrong commit imports perfectly and then mistokenises. See
`fishaudio_openaudio-s1-mini.py`, which has the same guard for the same reason.

REFERENCE TRANSCRIPT REQUIRED. `ServeReferenceAudio` carries `audio` and `text`
together and `generate_long` splices the two texts into one turn, so an empty
`text` claims the reference audio is silent. This row is `needs_ref_text=True`.

NO TORCHCODEC, AND NO `torchaudio.functional.resample` EITHER.
`ReferenceLoader.load_audio` calls `torchaudio.load`, which since torchaudio 2.9
raises `ImportError: TorchCodec is required` — and installing torchcodec means
pinning a matched FFmpeg into the venv to read a WAV soundfile already reads.
The resample is replaced for a separate reason: it is a compiled kernel whose
ABI must match the torch it was built against, and this host swaps torch for an
sm_120 build after the env is created. `soxr` is what librosa resamples with and
is already here behind `descript-audiotools`.

NO BATCH API. `launch_thread_safe_queue` sets `max_batch_size=1` on the KV cache
and serves one request at a time from a single worker thread. At 7B this row
will not fit many instances per card either, so it is simply a slow one.

NON-COMMERCIAL. `LICENSE.md` in the repo is the Fish Audio Research License:
research and evaluation only. Recorded here so the licence travels with the
data.
"""
# The import closure actually reached by `load()` and `synthesize()`, verified
# by walking `sys.modules` after a successful synthesis — not fish's
# `pyproject.toml`, which asks for gradio, wandb, pyaudio, modelscope and a
# hard `torch==2.8.0`. `transformers` is capped where upstream caps it and is
# load-bearing here: unlike S1-mini, this checkpoint's tokenizer really is an
# `AutoTokenizer`.
#
# `protobuf` carries `--no-deps` so the installer takes it last and alone:
# `descript-audiotools` pins `protobuf<3.20` while fish's generated proto code
# wants `>=3.20`, and one batch containing both simply fails to resolve.
# Upstream spells the same override as a uv `override-dependencies` entry.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "transformers<=4.57.3",
    "tiktoken",
    "lightning",
    "hydra-core",
    "loguru",
    "loralib",
    "pyrootutils",
    "natsort",
    "einops",
    "pydantic",
    "safetensors",
    "huggingface_hub",
    "librosa",
    "soundfile",
    "soxr",
    "descript-audio-codec",
    "protobuf>=3.20,<6 --no-deps",
]

# `transformers` is a protected package and this row needs it held below 5.x.
ISOLATED_ENV = True

# The plain checkout; the S1-mini row keeps its own at an older commit.
SOURCE_CLONES = ["fish-speech"]


import os
import sys

_WEIGHTS_REPO = "fishaudio/s2-pro"

_REPO_URL = "https://github.com/fishaudio/fish-speech.git"
_CLONE_NAME = "fish-speech"
_CLONE_PROBE = os.path.join("fish_speech", "inference_engine", "__init__.py")

# `main` as of 2026-08-22 ("fix: repair Docker workflow finalization", #1328),
# the revision this recipe was written and tested against. Pinned rather than
# tracked: `main` is where the S2 rewrite landed and it is still moving.
_COMMIT = "befe4001745417f8c42131739d862b8a6fdbd15a"

# The model card's `language:` block, all 83 of it. Wide enough that the
# interesting question is what the corpus has references for, not what the model
# claims; the plan's fifteen are all in here.
_SUPPORTED = {
    "zh", "en", "ja", "ko", "es", "pt", "ar", "ru", "fr", "de",
    "sv", "it", "tr", "no", "nl", "cy", "eu", "ca", "da", "gl",
    "ta", "hu", "fi", "pl", "et", "hi", "la", "ur", "th", "vi",
    "jw", "bn", "yo", "sl", "cs", "sw", "nn", "he", "ms", "uk",
    "id", "kk", "bg", "lv", "my", "tl", "sk", "ne", "fa", "af",
    "el", "bo", "hr", "ro", "sn", "mi", "yi", "am", "be", "km",
    "is", "az", "sd", "br", "sq", "ps", "mn", "ht", "ml", "sr",
    "sa", "te", "ka", "bs", "pa", "lt", "kn", "si", "hy", "mr",
    "as", "gu", "fo",
}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# `ServeTTSRequest`'s own defaults, restated so a change upstream cannot quietly
# move this dataset. `chunk_length` is the character width at which
# `generate_long` splits and re-joins; every clip here is one short sentence, so
# it never fires, but a zero would disable iterative prompting entirely.
_MAX_NEW_TOKENS = 1024
_TOP_P = 0.8
_REPETITION_PENALTY = 1.1
_TEMPERATURE = 0.8
_CHUNK_LENGTH = 200

_patched = False


class _Runtime:
    def __init__(self, engine, rate):
        self.engine = engine
        self.rate = int(rate)
        # `use_memory_cache="on"` already caches the VQ encode by audio hash
        # inside the engine; this only saves re-reading the file and its
        # sidecar, which the planner asks for thousands of times per language.
        self._refs = {}

    def reference(self, path: str):
        if path not in self._refs:
            with open(path, "rb") as handle:
                audio = handle.read()
            self._refs[path] = (audio, _reference_text(path))
        return self._refs[path]


def _language(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists.
        return "en"
    code = requested.split("-")[0]
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"{_WEIGHTS_REPO} does not list {language!r} among its 83 languages, "
            "and synthesising it anyway would file foreign phonemes under a "
            "language the model was never trained on"
        )
    return code


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "Fish Audio is a zero-shot cloner and needs a reference clip; got "
            f"voice_id={voice_id!r}"
        )
    return path


def _reference_text(path: str) -> str:
    """The reference transcript, from the `.txt` sidecar beside the clip."""
    sidecar = os.path.splitext(path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"{_WEIGHTS_REPO} needs the reference transcript and {path} has no "
            ".txt sidecar"
        )
    with open(sidecar, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise RuntimeError(f"the transcript beside {path} is empty")
    return text


def _git_src() -> str:
    """The directory the framework keeps its source checkouts in."""
    marker = "/git_src/"
    for entry in sys.path:
        if entry and marker in entry:
            return entry[: entry.index(marker) + len(marker) - 1]
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "axory_src")


def _ensure_clone() -> str:
    """Check out `fish_speech` at `_COMMIT`, and make it importable.

    Unlike the usual `SOURCE_CLONES` cold-start guard this also *verifies the
    revision*, because the two Fish rows share a URL and disagree about which
    commit they want, and because a plain `fish-speech` checkout is exactly what
    the solver's README scraper would leave here at whatever `main` happens to
    be that day.
    """
    import subprocess

    dest = os.path.join(_git_src(), _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"  [fish-s2] cloning {_REPO_URL} at {_COMMIT[:7]} into {dest}")
        # `--depth 1` cannot name an arbitrary commit, and the full history is
        # not worth the bandwidth, so fetch just the one object GitHub is
        # willing to serve by sha.
        subprocess.run(["git", "init", "-q", dest], check=True)
        subprocess.run(["git", "-C", dest, "remote", "add", "origin", _REPO_URL],
                       check=True)
        subprocess.run(
            ["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", _COMMIT],
            check=True,
        )
        subprocess.run(["git", "-C", dest, "checkout", "-q", _COMMIT], check=True)

    head = subprocess.run(
        ["git", "-C", dest, "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != _COMMIT:
        print(f"  [fish-s2] {dest} is at {head[:7]}, moving it to {_COMMIT[:7]}")
        subprocess.run(
            ["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", _COMMIT],
            check=True,
        )
        subprocess.run(["git", "-C", dest, "checkout", "-q", "--force", _COMMIT],
                       check=True)

    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        raise RuntimeError(f"checked out {_REPO_URL} but {_CLONE_PROBE} is not in {dest}")
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return dest


def _load_audio(self, reference_audio, sr):
    """`ReferenceLoader.load_audio` without torchaudio. See the docstring."""
    import io

    import numpy as np
    import soundfile as sf
    import soxr

    source = (io.BytesIO(reference_audio)
              if isinstance(reference_audio, bytes) else reference_audio)
    samples, original_sr = sf.read(source, dtype="float32", always_2d=True)
    # Upstream averages the channels; `always_2d` makes that one expression.
    mono = samples.mean(axis=1)
    if int(original_sr) != int(sr):
        mono = soxr.resample(mono, int(original_sr), int(sr))
    if mono.size == 0:
        raise RuntimeError("the reference clip decoded to no samples")
    return np.ascontiguousarray(mono, dtype="float32")


def _patch() -> None:
    """Replace the reference-audio file I/O.

    No `torchaudio.list_audio_backends` shim here, unlike the S1-mini recipe:
    at this commit `ReferenceLoader.__init__` already catches the
    `AttributeError` that torchaudio 2.9 introduced.
    """
    global _patched
    if _patched:
        return
    from fish_speech.inference_engine.reference_loader import ReferenceLoader

    ReferenceLoader.load_audio = _load_audio
    _patched = True


def _snapshot(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _compile_requested() -> bool:
    """Whether the caller wants `torch.compile`, read straight from the env.

    Read as a variable rather than imported from `axory.config`, because this
    recipe runs inside its own venv where the framework's own dependencies are
    not installed. The pool sets it on the worker's environment.
    """
    return os.getenv("AXORY_TORCH_COMPILE", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def load(hf_model_id: str, device: str):
    import torch

    _ensure_clone()
    _patch()

    from fish_speech.inference_engine import TTSInferenceEngine
    from fish_speech.models.dac.inference import load_model as load_decoder
    from fish_speech.models.text2semantic.inference import launch_thread_safe_queue

    target = device if str(device).startswith("cuda") else "cpu"
    precision = torch.bfloat16 if target != "cpu" else torch.float32
    snapshot = _snapshot(hf_model_id)

    # `torch.compile` on the decode step costs ~72 s of warmup on the first
    # clip and then raises this row from 7.1 to ~10.5 tokens/sec. Which way that
    # trades depends entirely on how long the instance lives, and only the
    # caller knows: the smoke ladder spawns a fresh pool for every rung and
    # would pay the warmup nine times over, while the production run spawns
    # once and generates for days. `axory run` sets the variable; `axory smoke`
    # does not. See `axory.config.torch_compile`.
    compiling = _compile_requested()
    llama_queue = launch_thread_safe_queue(
        checkpoint_path=snapshot,
        device=target,
        precision=precision,
        compile=compiling,
    )
    # The codec is a separate `codec.pth` in the same snapshot, instantiated
    # from a hydra config that lives in the checkout rather than the repo.
    decoder = load_decoder(
        config_name="modded_dac_vq",
        checkpoint_path=os.path.join(snapshot, "codec.pth"),
        device=target,
    )
    engine = TTSInferenceEngine(
        llama_queue=llama_queue,
        decoder_model=decoder,
        precision=precision,
        compile=compiling,
    )

    # Read rather than hard-coded as 44100: `inference()` reads it the same way
    # to label its own output, and a future codec at another rate should not be
    # written under the wrong one.
    rate = getattr(getattr(decoder, "spec_transform", None), "sample_rate", None)
    if rate is None:
        rate = decoder.sample_rate
    return _Runtime(engine, rate)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

    _language(language)
    audio, ref_text = runtime.reference(_reference_for(voice_id))

    request = ServeTTSRequest(
        text=text,
        references=[ServeReferenceAudio(audio=audio, text=ref_text)],
        format="wav",
        streaming=False,
        # Keyed by sha256 of the reference bytes, so the VQ encode of a given
        # speaker is paid once per worker rather than once per clip.
        use_memory_cache="on",
        # Deliberately unseeded: `set_seed` is only called when this is set, and
        # a dataset wants the variation between clips.
        seed=None,
        # Upstream's number/date expansion, which its own note says is what
        # keeps English and Chinese stable around digits.
        normalize=True,
        max_new_tokens=_MAX_NEW_TOKENS,
        top_p=_TOP_P,
        repetition_penalty=_REPETITION_PENALTY,
        temperature=_TEMPERATURE,
        chunk_length=_CHUNK_LENGTH,
    )

    final = None
    for result in runtime.engine.inference(request):
        if result.code == "error":
            raise RuntimeError(f"fish-speech failed on this text: {result.error}")
        if result.code == "final":
            final = result
    if final is None or final.audio is None:
        raise RuntimeError("fish-speech returned no final segment for this text")

    rate, wav = final.audio
    samples = np.asarray(wav, dtype="float32").squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("fish-speech produced no audio for this text")
    sf.write(out_wav, samples, int(rate))
    return int(rate)
