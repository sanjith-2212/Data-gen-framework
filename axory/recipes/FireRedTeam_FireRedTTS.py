"""FireRedTTS v1 — hand-written recipe. 30.0 hours, Chinese and English.

The catch here is that the GitHub repository moved on and the published
weights did not. `main` is the "FireRedTTS-1S" rewrite: it looks for a
`tokenizer/` directory, `speech_tokenizer/`, `semantic_llm.pt` and either an
acoustic pair or `flow.pt` + `bigvgan.pt`, and the only place those exist is
`FireRedTeam/FireRedTTS-1S`, as a single 11.7 GB zip. Meanwhile
`FireRedTeam/FireRedTTS` — the repo the catalog names, and the one the sheet
means — ships the original three files totalling 3.1 GB.

So this recipe pins the last commit before the 1S branch landed
(`3c1fb92`, "Create LICENSE"). That code is the match for those weights: it
asserts on exactly `fireredtts_gpt.pt`, `fireredtts_token2wav.pt` and
`fireredtts_speaker.bin`. Taking the 1S route instead would cost ~24 GB of
peak disk to unpack a zip on a volume that has to stay clear for generated
audio, for a model the sheet already budgets at v1.

Everything else is straightforward. The GPT stack is Tortoise-derived and
subclasses `GPT2PreTrainedModel` with its own `prepare_inputs_for_generation`
and tuple-shaped `past_key_values`; that has not survived the transformers 4.50
generation refactor, so upstream's `transformers==4.44.2` pin is kept rather
than fought. It is an isolated environment; nothing else sees it.

BigVGAN's fused CUDA activation is left off (`use_cuda_kernel` defaults to
False, and the import it guards — `from modules.bigvgan...` — is broken
upstream anyway). Text is normalised through WeTextProcessing with default
settings, so unlike GLM-TTS there is no cache-permission workaround needed.

`synthesize` takes only a prompt wav, never its transcript: the voice is
carried by a speaker embedding plus the prompt mel, not by a text-audio pair.
That is why the catalog row has no `needs_ref_text`.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — this is a 2024 dependency set.
    SOURCE_CLONES: empty; the checkout is pinned to a commit, which the
        solver's generic clone helper cannot express.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # See the module docstring: the GPT2 subclass predates the transformers
    # 4.50 generation refactor.
    "transformers==4.44.2",
    # transformers 4.44 refuses to import against hub 1.x, and the bootstrap
    # batch installs the newest hub before this list is seen. Stated as a range
    # so `tts_env` always hands it to the resolver instead of skipping it.
    "huggingface-hub<1.0",
    # librosa 0.10.2 and WeTextProcessing both predate the NumPy 2 removals.
    "numpy<2",
    # A floor instead of upstream's `diffusers==0.27.2`: that release imports
    # `huggingface_hub.cached_download`, deleted in hub 0.26, so honouring the
    # pin means pinning the hub backwards too. Only one symbol is used from it
    # — `models.activations.get_activation` — and that has been stable
    # throughout. Written as a range rather than bare, because `tts_env` skips
    # an unpinned package the env already has and would keep the old one.
    "diffusers>=0.31",
    "librosa==0.10.2",
    "soundfile",
    "einops",
    "tiktoken",
    "inflect",
    "regex",
    "sentencex",
    "lingua-language-detector",
    "WeTextProcessing",
]

ISOLATED_ENV = True
SOURCE_CLONES = []

import hashlib
import os
import subprocess
import sys
import threading
from contextlib import contextmanager

_REPO_URL = "https://github.com/FireRedTeam/FireRedTTS.git"
_CLONE_NAME = "FireRedTTS-1"
# The last commit before "create a new branch for fireredtts-1s". Its successor
# rearranges `fireredtts/fireredtts.py` into `fireredtts/models/` and changes
# every checkpoint name, so the marker below doubles as a version check.
_COMMIT = "3c1fb92"
_MARKER = os.path.join("fireredtts", "fireredtts.py")
_CONFIG = os.path.join("configs", "config_24k.json")

_MODEL_REPO = "FireRedTeam/FireRedTTS"
_REQUIRED = (
    "fireredtts_gpt.pt",
    "fireredtts_token2wav.pt",
    "fireredtts_speaker.bin",
)

_SAMPLE_RATE = 24000
_LANGUAGES = {"zh", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Root-level directory names in the checkout that would become importable
# namespace packages the moment its root goes on `sys.path`.
_SHADOWED = ("configs", "examples", "tools", "assets")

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
    # A full clone, not `--depth 1`: the commit wanted is eleven back from HEAD.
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


def _snapshot() -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        _MODEL_REPO, token=os.environ.get("HF_TOKEN") or None,
        # `config.json` in this repo is a zero-byte placeholder; the real
        # config lives in the checkout.
        allow_patterns=list(_REQUIRED),
    )
    missing = [n for n in _REQUIRED if not os.path.exists(os.path.join(path, n))]
    if missing:
        raise RuntimeError(f"{_MODEL_REPO} snapshot is missing {', '.join(missing)}")
    return path


@contextmanager
def _in_root(root: str):
    """Run with the checkout as the working directory.

    `configs/config_24k.json` names the flow codebook as
    `fireredtts/modules/flow/codebook.npy` — a path relative to the repository
    root, not to the module that loads it. Construction is the only place that
    reads it, so the chdir is confined to `load`.
    """
    previous = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


class _Runtime:
    def __init__(self, model, device: str):
        self.model = model
        self.device = device
        self.lock = threading.Lock()


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    del hf_model_id  # one checkpoint repo, named above

    root = _source_root()
    pretrained = _snapshot()
    target = str(device) if str(device).startswith("cuda") else "cpu"
    if target.startswith("cuda"):
        # `extract_spk_embeddings` moves its input with a bare
        # `.to(device="cuda")`, which means device 0 unless the process default
        # says otherwise. On the second GPU that is a device mismatch at the
        # first convolution. One worker serves one device, so setting the
        # default here is both safe and the smallest fix.
        torch.cuda.set_device(target)

    with _IMPORT_LOCK:
        _prime_path(root)
        from fireredtts.fireredtts import FireRedTTS

        with _in_root(root):
            model = FireRedTTS(
                config_path=os.path.join(root, _CONFIG),
                pretrained_path=pretrained,
                device=target,
            )

    return _Runtime(model, target)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch
    import torchaudio

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"FireRedTTS speaks {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )

    # `synthesize_base` asserts the prompt exists; there is no random-speaker
    # mode to fall back to, so an unusable reference is a hard error.
    reference = str(voice_id or "")
    if reference and reference not in _UNSPECIFIED:
        reference = os.path.abspath(reference)
    if not reference or reference in _UNSPECIFIED or not os.path.isfile(reference):
        raise RuntimeError("FireRedTTS clones only; it needs a reference clip")

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

    with runtime.lock:
        torch.manual_seed(digest % (2 ** 31 - 1))
        wav = runtime.model.synthesize(
            prompt_wav=reference, text=text, lang=code
        )

    if wav is None or wav.numel() == 0:
        raise RuntimeError("FireRedTTS returned an empty waveform")
    audio = wav.detach().float().cpu()
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    torchaudio.save(out_wav, audio, _SAMPLE_RATE)

    return _SAMPLE_RATE
