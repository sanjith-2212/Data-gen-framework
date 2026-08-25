"""MARS5-TTS — hand-written recipe. 40.4 hours in English.

WHAT WENT WRONG BEFORE: `ImportError: cannot import name 'init_weights' from
'utils' (.cache/git_src/Bert-VITS2/utils.py)`. Nothing in MARS5 imports
`init_weights` — `grep` across the whole repository finds neither the name nor
a bare `import utils`. The import came from another checkout entirely, because
`source_clone_dirs()` hands every worker every clone under `.cache/git_src`,
where eight repositories ship a top-level `utils.py`. A generated recipe
imported `models`, got HiFTNet's or vits's, and that asked `utils` for
`init_weights` and got Bert-VITS2's. This recipe sets `SOURCE_CLONES = []` and
brings its own checkout, so there is exactly one candidate for every name.

`CAMB-AI/MARS5-TTS` is two safetensors files, `mars5_ar.safetensors` and
`mars5_nar.safetensors`, with the two tokenizer models stored as *safetensors
metadata strings* rather than as files. There is no `config.json`, no
`model_type`, and the tokenisers are unreachable through any generic loader, so
the pipeline and `Auto*` tiers cannot begin. The code is the GitHub repo.

THE CHECKOUT LIVES OUTSIDE `.cache/git_src`, for the reason above and one more:
this repository's entry point is a top-level `inference.py`. Leaving the root on
the shared path makes `import inference` — a name three other projects here also
use — mean MARS5.

`Mars5TTS.from_pretrained` IS NOT USED. The class mixes in `ModelHubMixin`, but
the mixin's `from_pretrained` has changed its call into `_from_pretrained`
twice in recent `huggingface_hub` releases (`resume_download` came and went),
and MARS5's override predates both. Its body is fifteen lines of
`hf_hub_download` plus `safe_open`, reproduced here so the version of the hub
client in this venv cannot matter, and so a missing file is a named error
rather than a `KeyError` on `metadata['texttok.model']`.

DEEP CLONE NEEDS THE PROMPT'S TRANSCRIPT. `cfg.deep_clone=True` prepends the
reference transcript to the text and lets the AR model continue the prompt's
own codes; shallow clone throws the prompt codes away and is, per the model
card and the catalogue note, markedly worse. `axory.refspeakers` writes each
clip's transcript to a `.txt` sidecar, so the sidecar decides: present means
deep clone, absent means shallow. Note that upstream builds `text_tokens_full`
from `ref_transcript + ' ' + text` *before* it checks `deep_clone`, so passing
`None` is a `TypeError` even on the shallow path — the fallback is `""`, not
`None`.

`numpy<2` IS UPSTREAM'S PIN, KEPT. `encodec` 0.1.1 is a 2023 release that has
never been rebuilt against NumPy 2, and it is not optional here: the acoustic
tokeniser is `EncodecModel.encodec_model_24khz()`.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # See the docstring: encodec has not been rebuilt for NumPy 2.
    "numpy<2",
    "regex",
    "librosa",
    "soundfile",
    "vocos",
    "encodec",
    "safetensors",
    "huggingface-hub",
]

ISOLATED_ENV = True

# This recipe puts its own checkout on `sys.path`; nothing under
# `.cache/git_src` belongs in this worker. See the docstring.
SOURCE_CLONES = []

_REPO_URL = "https://github.com/Camb-ai/MARS5-TTS.git"

# Relative to the checkout root. The repo's own entry point.
_MARKER = "inference.py"

_RESOURCES = (
    "inference.py",
    os.path.join("mars5", "model.py"),
    os.path.join("mars5", "diffuser.py"),
    os.path.join("mars5", "ar_generate.py"),
    os.path.join("mars5", "minbpe", "regex.py"),
)

# Top-level names the checkout root contributes, evicted before it goes on the
# path so an `inference` or `mars5` that resolved elsewhere cannot be reused.
_SHADOWED = ("inference", "mars5", "hubconf")

_AR_FILE = "mars5_ar.safetensors"
_NAR_FILE = "mars5_nar.safetensors"

# `Mars5TTS.__init__` hard-codes it, and the Encodec tokeniser is the 24 kHz one.
_SAMPLE_RATE = 24000

_LANGUAGES = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Upstream's own README settings for the deep-clone example. `top_k=100` and
# `freq_penalty=3` are what the model card recommends over the dataclass
# defaults for prompts of a few seconds.
_TOP_K = 100
_TEMPERATURE = 0.7
_FREQ_PENALTY = 3
_REP_PENALTY_WINDOW = 100

_IMPORT_LOCK = threading.RLock()


class _Runtime:
    def __init__(self, model, config_cls, device):
        self.model = model
        self.config_cls = config_cls
        self.device = device
        # Decoding the prompt is cheap next to the AR pass, but a worker sees
        # the same handful of reference clips thousands of times.
        self.references: dict = {}


# ---------------------------------------------------------------------------
# Checkout
# ---------------------------------------------------------------------------

def _clone_parent() -> str:
    """Where the checkout goes: `.cache/model_src`, never `.cache/git_src`."""
    override = os.environ.get("AXORY_MODEL_SRC")
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (
        os.path.join(here, os.pardir, "model_src"),
        os.path.join(os.getcwd(), ".cache", "model_src"),
        os.path.join(os.path.expanduser("~"), ".cache", "axory", "model_src"),
    ):
        parent = os.path.abspath(candidate)
        try:
            os.makedirs(parent, exist_ok=True)
            return parent
        except OSError:
            continue
    raise RuntimeError("no writable directory for the MARS5 checkout")


def _candidates():
    yield os.environ.get("AXORY_MARS5_ROOT") or ""
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.abspath(os.path.join(here, os.pardir, "model_src", "mars5-tts"))
    yield os.path.abspath(os.path.join(os.getcwd(), ".cache", "model_src", "mars5-tts"))
    yield os.path.join(os.path.expanduser("~"), ".cache", "axory", "model_src", "mars5-tts")


def _mars5_root() -> str:
    """An existing checkout, or a fresh shallow clone.

    Unlike the other recipes this does not sweep `sys.path` for the marker:
    `inference.py` at a directory root is not evidence of anything.
    """
    for candidate in _candidates():
        if candidate and os.path.isfile(os.path.join(candidate, "mars5", "model.py")):
            return os.path.abspath(candidate)

    parent = _clone_parent()
    target = os.path.join(parent, "mars5-tts")
    staging = target + ".tmp"
    if os.path.isdir(staging):
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", _REPO_URL, staging],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    os.replace(staging, target)
    return target


def _prime_path(root: str) -> None:
    for name in _SHADOWED:
        module = sys.modules.get(name)
        origin = getattr(getattr(module, "__spec__", None), "origin", "") or ""
        if module is not None and not os.path.abspath(str(origin)).startswith(root):
            sys.modules.pop(name, None)
    if sys.path[:1] != [root]:
        while root in sys.path:
            sys.path.remove(root)
        sys.path.insert(0, root)


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def _checkpoint(path: str) -> dict:
    """Upstream's `_from_pretrained` body, over a file we already have.

    The tokenisers live in the safetensors *metadata*, so a file that opens
    fine can still be unusable; both keys are checked by name.
    """
    from safetensors import safe_open

    ckpt: dict = {"model": {}}
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        missing = [key for key in ("texttok.model", "speechtok.model")
                   if key not in metadata]
        if missing:
            raise RuntimeError(
                f"{path} carries no {', '.join(missing)} in its safetensors "
                "metadata; MARS5 stores its tokenisers there, not as files"
            )
        ckpt["vocab"] = {
            "texttok.model": metadata["texttok.model"],
            "speechtok.model": metadata["speechtok.model"],
        }
        for key in handle.keys():
            ckpt["model"][key] = handle.get_tensor(key)
    return ckpt


def _download(hf_model_id: str, filename: str) -> str:
    if os.path.isdir(hf_model_id):
        path = os.path.join(hf_model_id, filename)
        if not os.path.isfile(path):
            raise RuntimeError(f"{hf_model_id} has no {filename}")
        return path

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=hf_model_id,
        filename=filename,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _reference_text(path: str) -> str:
    """The clip's `.txt` sidecar, or "" for shallow clone.

    Written without importing `axory`: recipes run in isolated virtualenvs
    where only their own `PIP_PACKAGES` are installed.
    """
    sidecar = os.path.splitext(path)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# Recipe contract
# ---------------------------------------------------------------------------

def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    root = _mars5_root()
    missing = [name for name in _RESOURCES
               if not os.path.exists(os.path.join(root, name))]
    if missing:
        raise RuntimeError(
            f"the MARS5 checkout at {root} is missing {', '.join(missing)}; "
            "delete the directory and let this recipe re-clone it"
        )

    ar_ckpt = _checkpoint(_download(hf_model_id, _AR_FILE))
    nar_ckpt = _checkpoint(_download(hf_model_id, _NAR_FILE))

    with _IMPORT_LOCK:
        _prime_path(root)
        from inference import InferenceConfig, Mars5TTS

    model = Mars5TTS(ar_ckpt, nar_ckpt, device=device)
    model.eval()
    return _Runtime(model, InferenceConfig, device)


def synthesize(runtime, text, out_wav, *, voice_id="default", language="Auto"):
    import soundfile as sf
    import torch

    tag = (language or "").strip().lower().split("-")[0].split("_")[0]
    if tag and tag not in _UNSPECIFIED and tag not in _LANGUAGES:
        raise RuntimeError(f"MARS5 speaks English; asked for {language!r}")

    reference = (voice_id or "").strip()
    if reference.lower() in _UNSPECIFIED or not os.path.isfile(reference):
        raise RuntimeError(
            "MARS5 is a prompt-continuation cloner and needs a reference clip; "
            f"got voice_id={voice_id!r}"
        )

    cached = runtime.references.get(reference)
    if cached is None:
        import librosa

        samples, _ = librosa.load(reference, sr=_SAMPLE_RATE, mono=True)
        cached = (torch.from_numpy(samples), _reference_text(reference))
        runtime.references[reference] = cached
    ref_audio, ref_transcript = cached

    cfg = runtime.config_cls(
        # Empty sidecar means we cannot tell the model which part of what it
        # hears is already spoken; see the docstring.
        deep_clone=bool(ref_transcript),
        top_k=_TOP_K,
        temperature=_TEMPERATURE,
        freq_penalty=_FREQ_PENALTY,
        rep_penalty_window=_REP_PENALTY_WINDOW,
    )

    # AR decoding samples; identical text has to give identical audio for a
    # resumed run to be able to skip work it already uploaded.
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    torch.manual_seed(digest % (2 ** 31 - 1))

    with torch.no_grad():
        _ar_codes, wav = runtime.model.tts(text, ref_audio, ref_transcript, cfg=cfg)

    wav = wav.detach().to("cpu", torch.float32).squeeze()
    if wav.ndim != 1 or wav.numel() < 16:
        raise RuntimeError(
            f"MARS5 returned {tuple(wav.shape)} samples for {text[:60]!r}"
        )
    sf.write(str(out_wav), wav.numpy(), _SAMPLE_RATE)
    return _SAMPLE_RATE
