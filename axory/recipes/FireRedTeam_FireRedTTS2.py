"""FireRedTTS-2 — hand-written recipe. 30.0 hours, seven languages.

Upstream is a normal Python package (`fireredtts2/`) in a normal repository, so
this is one of the easy ones: clone, snapshot the checkpoints, call
`FireRedTTS2.generate_monologue`. The HF repo's top level is exactly the
`pretrained_dir` layout the constructor asserts on — `config_llm.json`,
`llm_pretrain.pt`, `config_codec.json`, `codec.pt` and a bundled `Qwen2.5-1.5B/`
— so nothing has to be rearranged.

Two things the requirements file gets wrong for our purposes. It lists `gradio`,
`optuna` and `tensorboard`, none of which the package imports (they belong to
the demo and the training scripts); an AST sweep of `fireredtts2/` turns up only
einops, huggingface_hub, numpy, torch, torchaudio, torchtune, tqdm and
transformers. And it lists `torchtune` without `torchao`, which torchtune's
`__init__` hard-requires — that omission is what the solver hit.

`self.sample_rate = 16000` on the model object is a red herring: 16 kHz is the
rate the *reference* clip is resampled to before tokenising. The codec decodes
at 24 kHz, which is what the Gradio demo returns and what this recipe writes.

`generate_monologue` asserts a transcript whenever a reference clip is given,
and prepends it to the target line so the model reads one continuous utterance.
`axory.refspeakers` leaves the transcript in a `.txt` sidecar; with no sidecar
the recipe falls back to the random-speaker branch, which is a legitimate mode
of the model rather than a degraded one.

The `while True` retry loop inside `generate_monologue` re-rolls whenever fewer
than 18 codec frames come back (under a second of audio). Left alone: it is
upstream's own guard against the empty generations this model occasionally
produces, and it terminates in practice.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — torchtune 0.6.1 pulls a torch of its own opinion.
    SOURCE_CLONES: the one checkout this recipe imports from.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "transformers",
    "numpy",
    "einops",
    "tqdm",
    "huggingface-hub",
    "soundfile",
    "torchtune",
    # Not in upstream's requirements.txt, and torchtune's `__init__` raises
    # ImportError without it before any FireRedTTS code runs: importing
    # `torchtune.models.qwen2` drags in `torchtune.datasets`, which reaches
    # `torchao.dtypes.nf4tensor` for QLoRA types this recipe never uses.
    # torchao deleted that module in 0.16; 0.15 is the last release that has
    # it. None of it is touched at inference — it is an import-time tax.
    "torchao<0.16",
]

ISOLATED_ENV = True
SOURCE_CLONES = ["FireRedTTS2"]

import hashlib
import os
import subprocess
import sys
import threading

_REPO_URL = "https://github.com/FireRedTeam/FireRedTTS2.git"
_CLONE_NAME = "FireRedTTS2"
_MARKER = os.path.join("fireredtts2", "fireredtts2.py")

_MODEL_REPO = "FireRedTeam/FireRedTTS2"
# The five paths `FireRedTTS2.__init__` asserts on, checked here so a truncated
# download reports itself instead of tripping a bare `assert`.
_REQUIRED = (
    "config_llm.json",
    "llm_pretrain.pt",
    "config_codec.json",
    "codec.pt",
    "Qwen2.5-1.5B/config.json",
)

# The codec's decode rate. `FireRedTTS2.sample_rate` is 16000 and refers to the
# reference clip, not the output.
_SAMPLE_RATE = 24000
_LANGUAGES = {"zh", "en", "ja", "ko", "fr", "de", "ru"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

_IMPORT_LOCK = threading.Lock()


def _git_src() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", "git_src")


def _source_root() -> str:
    target = os.path.join(_git_src(), _CLONE_NAME)
    if os.path.isfile(os.path.join(target, _MARKER)):
        return target
    os.makedirs(_git_src(), exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", _REPO_URL, target],
        check=True, capture_output=True, text=True,
    )
    if not os.path.isfile(os.path.join(target, _MARKER)):
        raise RuntimeError(f"cloned {_REPO_URL} but {_MARKER} is missing")
    return target


def _snapshot() -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        _MODEL_REPO, token=os.environ.get("HF_TOKEN") or None,
        # The post-trained LLM drives the two-speaker dialogue mode, which this
        # recipe never uses; it is another 6 GB on a 250 GB disk.
        ignore_patterns=["llm_posttrain.pt", "*.md"],
    )
    missing = [n for n in _REQUIRED if not os.path.exists(os.path.join(path, n))]
    if missing:
        raise RuntimeError(f"{_MODEL_REPO} snapshot is missing {', '.join(missing)}")
    return path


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

    with _IMPORT_LOCK:
        if root not in sys.path:
            sys.path.insert(0, root)
        from fireredtts2.fireredtts2 import FireRedTTS2

        model = FireRedTTS2(
            pretrained_dir=pretrained,
            gen_type="monologue",
            device=target,
            # The constructor checks `torch.cuda.is_bf16_supported()` itself and
            # falls back, so this is a request rather than an assertion.
            use_bf16=target != "cpu",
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
            f"FireRedTTS-2 speaks {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )

    reference = str(voice_id or "")
    if reference in _UNSPECIFIED or not os.path.isfile(reference):
        reference = ""

    prompt_text = ""
    if reference:
        sidecar = os.path.splitext(reference)[0] + ".txt"
        if os.path.isfile(sidecar):
            with open(sidecar, "r", encoding="utf-8") as handle:
                prompt_text = handle.read().strip()
        if not prompt_text:
            # `generate_monologue` asserts on this pairing, and an assert deep
            # in a worker is a worse message than one from here.
            reference = ""

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

    with runtime.lock:
        torch.manual_seed(digest % (2 ** 31 - 1))
        audio = runtime.model.generate_monologue(
            text=text,
            prompt_wav=reference or None,
            prompt_text=prompt_text or None,
            temperature=0.75,
            topk=20,
        )

    if audio is None or audio.numel() == 0:
        raise RuntimeError("FireRedTTS-2 returned an empty waveform")
    wav = audio.detach().float().cpu()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(out_wav, wav, _SAMPLE_RATE)

    return _SAMPLE_RATE
