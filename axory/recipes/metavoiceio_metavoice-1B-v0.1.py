"""MetaVoice-1B — hand-written recipe. 22.5 hours, English only.

The published inference path is `fam.llm.fast_inference.TTS`, and this recipe
drives that class rather than reimplementing it: a first-stage 1.3B LLM emits
interleaved EnCodec tokens, a second-stage LLM fills the remaining codebooks,
`audiocraft`'s multi-band diffusion turns those into a 24 kHz waveform, and
DeepFilterNet denoises the result. The last step resamples to 48 kHz, so the
file this recipe returns is 48 kHz even though the codec is 24 kHz — the rate
is read back off the finished file rather than asserted here.

Four things about that class have to be adjusted, all of them in `load`:

* `check_audio_file` rejects any reference shorter than 30 s. Every clip in the
  reference pool is 5-11 s by design, and the check guards nothing structural —
  the speaker encoder happily embeds a short clip — so it is replaced with a
  no-op. Expect prompts this short to track the reference less closely than
  upstream's demos.
* `build_model` is called with `compile=True, compile_prefill=True`, which is
  `torch.compile(..., mode="max-autotune", fullgraph=True)` on a hand-rolled
  attention stack. That is minutes of warm-up per worker and a class of failure
  this recipe cannot debug per model, so both are forced off.
* `fam/telemetry/posthog.py` sends the *synthesised text* to a PostHog project
  on every call. Its opt-out is `if not bool(os.getenv("ANONYMIZED_TELEMETRY",
  True))`, which never fires for the documented `ANONYMIZED_TELEMETRY=False`:
  `bool("False")` is True. `PosthogClient.capture` is therefore replaced
  outright, and the env var set to the empty string as a second line.
* That same module calls `dotenv.load_dotenv()` at import. `find_dotenv` walks
  up from the file, and the checkout sits under this repository, so it would
  read the project `.env` — every credential in it — into the worker's
  environment. `load_dotenv` is stubbed for the duration of the import.

`audiocraft` is installed `--no-deps`: it pins `torch==2.1.0`,
`torchvision==0.16.0` and `torchtext==0.16.0`, none of which exist for this
GPU, and it never imports the last two. Its real import-time needs are listed
out by hand below. `xformers` is among them — `audiocraft/modules/
transformer.py` does a bare `from xformers import ops` — but only as an import:
`_efficient_attention_backend` defaults to `'torch'` and nothing on the
diffusion path asks for the memory-efficient branch. Current xformers is a thin
3 MB wrapper over torch's own kernels, so it costs nothing to satisfy honestly.

`PYTHON_VERSION` is 3.11 because DeepFilterNet's Rust extension
(`deepfilterlib`) publishes no cp312 wheel; on 3.12 it would have to be built
from source. Everything else here is a 2024 dependency set that prefers 3.11
anyway.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — numpy<2 and a pre-5 transformers.
    PYTHON_VERSION: 3.11, for the DeepFilterNet wheel.
    SOURCE_CLONES: empty; the checkout is pinned to a commit and its root
        shadows several common module names, so it is managed here.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # DeepFilterNet, audiocraft 1.2 and librosa's numba stack all predate the
    # NumPy 2 removals.
    "numpy<2",
    # Only reached through audiocraft's conditioners, which import
    # `RobertaTokenizer`/`T5EncoderModel` at module scope. Kept below 5 so that
    # import keeps resolving; nothing on the MetaVoice path uses it.
    "transformers<5",
    "huggingface-hub<1.0",
    "tiktoken",
    "tqdm",
    "einops",
    "librosa",
    "soundfile",
    "julius",
    "pydub",
    "tyro",
    "click",
    "python-dotenv",
    "posthog",
    "pandas",
    # audiocraft's import-time dependencies, listed here because it is
    # installed `--no-deps`. See the module docstring.
    "encodec",
    # Pinned to what upstream's own lockfile used: audiocraft reads containers
    # through `av.open` and that API has drifted since.
    "av==12.0.0",
    "omegaconf",
    "flashy",
    "dora-search",
    "treetable",
    "colorlog",
    "num2words",
    "spacy",
    "torchmetrics",
    "sentencepiece",
    "protobuf",
    "xformers",
    # The enhancer. `deepfilterlib` is the Rust half — see PYTHON_VERSION.
    "deepfilternet",
    # See the module docstring: the pins in this package's metadata would
    # replace this env's Blackwell-capable torch with 2.1.0.
    "audiocraft==1.2.0 --no-deps",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.11"
SOURCE_CLONES = []

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager

_REPO_URL = "https://github.com/metavoiceio/metavoice-src.git"
_CLONE_NAME = "metavoice-src"
# "Update posthog.py (#185)", the tip at the time of writing. The repository is
# archived, so this is a formality — but the telemetry and audio-length patches
# below are written against exactly this file layout.
_COMMIT = "de3fa21"
_MARKER = os.path.join("fam", "llm", "fast_inference.py")

_SAMPLE_RATE_HINT = 48000
_LANGUAGES = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Root-level names in the checkout that would become importable the moment its
# root goes on `sys.path`. `datasets` and `data` are the dangerous pair: both
# are bare directories, so they win as namespace packages over the real
# `datasets` distribution that transformers reaches for.
_SHADOWED = ("data", "datasets", "tests", "assets", "app", "serving", "setup")

_IMPORT_LOCK = threading.Lock()


def _clone_parent() -> str:
    """`.cache/model_src`, beside the solver's caches but not on its path."""
    here = os.path.dirname(os.path.abspath(__file__))
    # Two levels up from either `.cache/tts_recipes/` or `axory/recipes/`.
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", "model_src")


def _source_root() -> str:
    target = os.path.join(_clone_parent(), _CLONE_NAME)
    if os.path.isfile(os.path.join(target, _MARKER)):
        return target
    os.makedirs(_clone_parent(), exist_ok=True)
    subprocess.run(
        ["git", "clone", _REPO_URL, target],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["git", "-C", target, "checkout", "--detach", _COMMIT],
        check=True, capture_output=True, text=True,
    )
    if not os.path.isfile(os.path.join(target, _MARKER)):
        raise RuntimeError(
            f"cloned {_REPO_URL} at {_COMMIT} but {_MARKER} is missing"
        )
    return target


def _prime_path(root: str) -> None:
    if root in sys.path:
        return
    for name in _SHADOWED:
        existing = sys.modules.get(name)
        if existing is not None:
            origin = getattr(existing, "__file__", "") or ""
            if not origin.startswith(root):
                del sys.modules[name]
    sys.path.insert(0, root)


def _shim_torchaudio_info() -> None:
    """Give DeepFilterNet back `torchaudio.info` and `AudioMetaData`.

    `df/io.py` opens with `from torchaudio.backend.common import
    AudioMetaData` and calls `ta.info(file)` for exactly one field, the sample
    rate. torchaudio deleted both when it handed file I/O to torchcodec;
    `load` and `save` survived, so this is the whole gap. soundfile is already
    installed here and reads the header without decoding the file.
    """
    import types

    import torchaudio

    if "torchaudio.backend.common" in sys.modules:
        return

    class AudioMetaData:
        """The five fields the removed class carried, in its order."""

        def __init__(self, sample_rate: int, num_frames: int, num_channels: int,
                     bits_per_sample: int = 0, encoding: str = "UNKNOWN"):
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding

    def info(filepath, format=None):
        import soundfile

        meta = soundfile.info(str(filepath))
        return AudioMetaData(
            int(meta.samplerate), int(meta.frames), int(meta.channels),
            encoding=str(meta.subtype or "UNKNOWN"),
        )

    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData
    backend = sys.modules.get("torchaudio.backend")
    if backend is None:
        backend = types.ModuleType("torchaudio.backend")
        sys.modules["torchaudio.backend"] = backend
        torchaudio.backend = backend
    backend.common = common
    sys.modules["torchaudio.backend.common"] = common
    torchaudio.AudioMetaData = AudioMetaData
    if not hasattr(torchaudio, "info"):
        torchaudio.info = info


def _import_fam():
    """Import `fam.llm.fast_inference` with its two import-time hazards shut.

    Both are in `fam/telemetry/posthog.py`, which the entry point imports
    transitively, and both only ever run once — hence doing this around the
    import rather than after it.
    """
    import dotenv

    _shim_torchaudio_info()

    # `bool("False")` is True, so upstream's documented opt-out does nothing.
    # The empty string is the one value its check actually reads as off. The
    # `capture` override below is what really stops it; this is for anything
    # that constructs its own client.
    os.environ["ANONYMIZED_TELEMETRY"] = ""

    original_load = dotenv.load_dotenv
    dotenv.load_dotenv = lambda *args, **kwargs: False
    try:
        from fam.telemetry import posthog as fam_posthog

        fam_posthog.PosthogClient.capture = lambda self, event: None

        from fam.llm import fast_inference
    finally:
        dotenv.load_dotenv = original_load

    return fast_inference


def _disarm(fast_inference) -> None:
    """Drop the 30 s reference check and the `torch.compile` warm-up."""
    if getattr(fast_inference, "_axory_patched", False):
        return

    fast_inference.check_audio_file = lambda *args, **kwargs: None

    original_build = fast_inference.build_model

    def build_model(*args, **kwargs):
        kwargs["compile"] = False
        kwargs["compile_prefill"] = False
        return original_build(*args, **kwargs)

    fast_inference.build_model = build_model
    fast_inference._axory_patched = True


@contextmanager
def _legacy_torch_load():
    """Restore `torch.load`'s pre-2.6 default for the duration of the load.

    Every checkpoint on this path is a plain pickle written in 2023-24 and
    carrying live objects: the multi-band diffusion package embeds
    `omegaconf.DictConfig` training configs, and MetaVoice's own two stages
    embed their model config the same way. `weights_only=True` rejects all of
    it. Allowlisting via `add_safe_globals` would mean chasing omegaconf's
    container-metadata types one exception at a time and would still be a
    trust decision, so the trust is stated once, here, and scoped to `load`:
    the three repositories read are `metavoiceio/metavoice-1B-v0.1`,
    `facebook/multiband-diffusion` and `facebook/encodec_24khz`.
    """
    import torch

    original = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


class _Runtime:
    def __init__(self, tts, device: str, output_dir: str):
        self.tts = tts
        self.device = device
        self.output_dir = output_dir
        self.lock = threading.Lock()


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    target = str(device)
    if not target.startswith("cuda"):
        # `fam/llm/decoders.py` builds its token tensor with a bare
        # `device="cuda"`, and the multi-band diffusion model is loaded to the
        # same place. There is no CPU path to fall back to.
        raise RuntimeError("MetaVoice-1B needs CUDA; decoding is hard-wired to it")
    # Same bare `"cuda"` as above: without this it means device 0 regardless of
    # which GPU this worker was given. One worker serves one device, so moving
    # the process default is both safe and the smallest fix.
    torch.cuda.set_device(target)

    root = _source_root()
    output_dir = tempfile.mkdtemp(prefix="metavoice-")

    with _IMPORT_LOCK, _legacy_torch_load():
        _prime_path(root)
        # The import itself loads weights: `fam/llm/decoders.py` builds the
        # multi-band diffusion model at module scope.
        fast_inference = _import_fam()
        _disarm(fast_inference)
        tts = fast_inference.TTS(
            model_name=hf_model_id or "metavoiceio/metavoice-1B-v0.1",
            output_dir=output_dir,
        )

    return _Runtime(tts, target, output_dir)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(f"MetaVoice-1B speaks English, not {code!r}")

    # There is no random-speaker mode: `synthesise` takes the reference as a
    # positional argument and the speaker embedding is the only voice control.
    reference = str(voice_id or "")
    if reference and reference not in _UNSPECIFIED:
        reference = os.path.abspath(reference)
    if not reference or reference in _UNSPECIFIED or not os.path.isfile(reference):
        raise RuntimeError("MetaVoice-1B clones only; it needs a reference clip")

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

    with runtime.lock:
        torch.manual_seed(digest % (2 ** 31 - 1))
        try:
            produced = runtime.tts.synthesise(text, reference)
        except ValueError as exc:
            # `normalize_text` refuses any codepoint above 255. That is the
            # model's real limit — its BPE has no coverage there — so surface
            # it as a rejection rather than a crash.
            raise RuntimeError(f"MetaVoice-1B cannot voice this text: {exc}") from exc

    try:
        if not produced or not os.path.isfile(produced):
            raise RuntimeError("MetaVoice-1B produced no audio file")
        info = sf.info(produced)
        if info.frames == 0:
            raise RuntimeError("MetaVoice-1B returned an empty waveform")
        shutil.copyfile(produced, out_wav)
        sample_rate = int(info.samplerate)
    finally:
        # The decoder names its own files inside `output_dir` and never cleans
        # up; on a 3,400-hour run that directory would outgrow the disk.
        for stale in os.listdir(runtime.output_dir):
            path = os.path.join(runtime.output_dir, stale)
            if os.path.isfile(path):
                os.remove(path)

    return sample_rate
