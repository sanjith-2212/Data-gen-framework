"""GLM-TTS — hand-written recipe. 37.5 hours, Chinese and English.

The solver kept failing with `No module named 'glm_tts'`, which is a name it
invented: upstream is a directory of scripts, not a package. `glmtts_inference.py`
sits at the repository root and imports `cosyvoice`, `utils`, `llm` and `flow`
as top-level modules, so the root has to be on `sys.path` — and a root that
donates `utils`, `llm`, `flow` and `tools` to every importer is exactly the kind
of checkout that must not live in `.cache/git_src`. It is under
`.cache/model_src` instead, and `SOURCE_CLONES = []` keeps the other forty
checkouts off this worker's path.

Rather than reimplement the pipeline, this recipe imports `glmtts_inference` and
calls its own `load_models` and `generate_long`. `generate_long` takes every
piece of state as an argument, so it is safe to call outside the script's
`__main__`; only `jsonl_generate` reads module globals, and that is the part
this recipe replaces — it reads a JSONL of prompts and writes a folder of WAVs,
which is not the contract here.

Four things upstream assumes that have to be arranged first:

* **Paths are relative to the working directory.** `load_models` opens
  `ckpt/speech_tokenizer`, `ckpt/llm`, `ckpt/flow/flow.pt`,
  `ckpt/vq32k-phoneme-tokenizer` and `ckpt/hift/hift.pt`, and `load_frontends`
  defaults to `frontend/campplus.onnx` inside the checkout. So `ckpt` becomes a
  symlink to the `zai-org/GLM-TTS` snapshot — whose top level is already
  `flow/ hift/ llm/ speech_tokenizer/ vq32k-phoneme-tokenizer/`, exactly the
  layout the script expects — and both load and synthesis run with the checkout
  as the working directory.
* **`DEVICE` is a module global**, computed at import as plain `cuda`. With two
  cards and several instances per card that is the wrong one often enough to
  matter, so it is overwritten with the device this worker was given before
  `load_models` is called.
* **`torch.npu.is_available()` is called unconditionally** in
  `_extract_spk_embedding`, guarded by nothing. On an NVIDIA build of torch
  there is no `torch.npu` attribute at all, so speaker-embedding extraction —
  which every clone goes through — raises `AttributeError` on the first clip. A
  stub that answers False is installed before the first call.
* **The Chinese text normaliser recompiles its FSTs at every construction.**
  `TextFrontEnd` passes `overwrite_cache=True` to WeTextProcessing's
  `ZhNormalizer`, which costs a minute or two of load time and writes into the
  installed package; with ten instances warming up together that is ten
  redundant compiles racing on the same files. The constructor is wrapped to
  pass False and reuse the shipped cache.

`ttsfrd` — Alibaba's closed-source frontend — is imported in a `try` and falls
back to WeTextProcessing, which is the path taken here; the fallback is why
`WeTextProcessing` (and therefore `pynini`, which does publish cp312 manylinux
wheels) is in `PIP_PACKAGES`.

The LLM is loaded in float32, as upstream does. bfloat16 would halve the
weights and roughly double throughput, but a TTS LM that drifts produces
plausible-sounding wrong audio rather than an error, and nothing here would
catch that; the allocation is affordable at fp32.

Cloning only: the prompt is a reference clip plus its transcript, and
`axory.refspeakers` leaves the transcript in a `.txt` sidecar. Without one there
is no `prompt_text` to tokenise, so the recipe refuses rather than emitting the
mumble an empty prompt produces.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — the `transformers` pin conflicts with the shared venv.
    SOURCE_CLONES: empty; the checkout is this recipe's own, under `model_src`.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # Upstream's pin. The LLM is a stock Llama, but the tokenizer directory
    # ships `tokenization_chatglm.py` and is loaded with `trust_remote_code`,
    # which is the kind of thing a major release renames out from under you.
    "transformers==4.57.3",
    "safetensors",
    "numpy",
    "scipy",
    "soundfile",
    "librosa",
    "einops",
    # `llm/glmtts.py` and `flow/dit.py`.
    "x-transformers",
    "peft",
    "hyperpyyaml",
    "PyYAML",
    # `campplus.onnx` and the speech tokenizer both run through ORT.
    "onnxruntime-gpu",
    # The `tn.chinese` / `tn.english` normalisers the frontend falls back to
    # when `ttsfrd` is absent, which it always is outside Alibaba.
    "WeTextProcessing",
    "inflect",
    "contractions",
    "jieba",
    "pypinyin",
    # Both imported at the top of `cosyvoice/utils/frontend_utils.py`, which
    # `frontend.py` pulls in unconditionally: `emoji` for stripping emoji out of
    # input text, `pronouncing` for the CMU-dict lookups in the English G2P.
    "emoji",
    "pronouncing",
    "zhconv",
    "zhon",
    "sentencepiece",
    "tiktoken",
    "matplotlib",
    "tqdm",
    "huggingface-hub",
]

ISOLATED_ENV = True
SOURCE_CLONES = []

import hashlib
import os
import subprocess
import sys
import threading
import types
from contextlib import contextmanager

_REPO_URL = "https://github.com/zai-org/GLM-TTS.git"
# At the repository root and nowhere else, so its presence means a whole clone.
_MARKER = "glmtts_inference.py"
# Top-level names this checkout would otherwise donate to every importer.
_SHADOWED = ("utils", "llm", "flow", "tools", "cosyvoice", "configs", "frontend",
             "grpo", "glmtts_inference")

_CKPT_REPO = "zai-org/GLM-TTS"
# One file from each of the five sub-models, so a truncated download is caught
# here rather than three minutes into `load_models`.
_CKPT_REQUIRED = (
    "llm/config.json",
    "llm/model.safetensors.index.json",
    "flow/flow.pt",
    "flow/config.yaml",
    "hift/hift.pt",
    "speech_tokenizer/model.safetensors",
    "vq32k-phoneme-tokenizer/tokenizer.model",
)

_SAMPLE_RATE = 24000
_LANGUAGES = {"zh", "en"}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Serialises the `sys.path` mutation, the working-directory switch and the
# imports that depend on both.
_IMPORT_LOCK = threading.Lock()


def _clone_parent() -> str:
    """`.cache/model_src`, beside the solver's caches but not on its path."""
    here = os.path.dirname(os.path.abspath(__file__))
    # Two levels up from either `.cache/tts_recipes/` or `axory/recipes/`.
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", "model_src")


def _candidates() -> list[str]:
    parent = _clone_parent()
    return [
        os.path.join(parent, "GLM-TTS"),
        # Where the solver's own git fallback would have put it.
        os.path.join(os.path.dirname(parent), "git_src", "GLM-TTS"),
    ]


def _source_root() -> str:
    for path in _candidates():
        if os.path.isfile(os.path.join(path, _MARKER)):
            return path
    target = _candidates()[0]
    os.makedirs(os.path.dirname(target), exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", _REPO_URL, target],
        check=True, capture_output=True, text=True,
    )
    if not os.path.isfile(os.path.join(target, _MARKER)):
        raise RuntimeError(f"cloned {_REPO_URL} but {_MARKER} is missing")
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
        _CKPT_REPO, token=os.environ.get("HF_TOKEN") or None,
        # `vocos2d/generator_jit.ckpt` is the 32 kHz vocoder; this recipe runs
        # at 24 kHz and loads HiFT instead.
        ignore_patterns=["vocos2d/*", "*.md"],
    )
    missing = [n for n in _CKPT_REQUIRED if not os.path.exists(os.path.join(path, n))]
    if missing:
        raise RuntimeError(f"{_CKPT_REPO} snapshot is missing {', '.join(missing)}")
    return path


def _link_checkpoints(root: str, snapshot: str) -> None:
    """Point `<root>/ckpt` at the snapshot, replacing a stale link."""
    link = os.path.join(root, "ckpt")
    if os.path.islink(link):
        if os.path.realpath(link) == os.path.realpath(snapshot):
            return
        os.unlink(link)
    elif os.path.exists(link):
        raise RuntimeError(f"{link} exists and is not a symlink; refusing to replace it")
    os.symlink(snapshot, link)


def _install_npu_stub() -> None:
    """Answer `torch.npu.is_available()` with False instead of AttributeError."""
    import torch

    if not hasattr(torch, "npu"):
        stub = types.SimpleNamespace(is_available=lambda: False)
        torch.npu = stub  # type: ignore[attr-defined]


def _patch_normalizer(frontend_module) -> None:
    """Stop `TextFrontEnd` recompiling the Chinese FSTs on every construction."""
    original = frontend_module.ZhNormalizer

    def _cached(*args, **kwargs):
        kwargs["overwrite_cache"] = False
        return original(*args, **kwargs)

    frontend_module.ZhNormalizer = _cached


@contextmanager
def _in_root(root: str):
    previous = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


class _Runtime:
    def __init__(self, module, root: str, device, parts):
        self.module = module
        self.root = root
        self.device = device
        self.frontend, self.text_frontend, self.speech_tokenizer, self.llm, self.flow = parts
        self.lock = threading.Lock()
        # Reference clips are re-used across a whole (model, language) block, so
        # the tokenise/embed/mel work is done once per clip, not once per line.
        self.prompts: dict = {}


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    del hf_model_id  # one checkpoint repo, named above

    root = _source_root()
    _link_checkpoints(root, _snapshot())
    _install_npu_stub()

    target = torch.device(str(device) if str(device).startswith("cuda") else "cpu")

    with _IMPORT_LOCK:
        _prime_path(root)
        with _in_root(root):
            from cosyvoice.cli import frontend as _frontend

            _patch_normalizer(_frontend)

            import glmtts_inference as _glm

            # Module global, read by `load_models` and `load_frontends`; the
            # default is bare `cuda`, which is not the card this worker owns.
            _glm.DEVICE = target
            parts = _glm.load_models(use_phoneme=False, sample_rate=_SAMPLE_RATE)

    return _Runtime(_glm, root, target, parts)


def _prompt_state(runtime, reference: str, prompt_text: str):
    """Tokens, mel and speaker embedding for a reference clip, computed once."""
    import torch

    cached = runtime.prompts.get(reference)
    if cached is not None:
        return cached

    frontend = runtime.frontend
    normalised = runtime.text_frontend.text_normalize(prompt_text)
    # The trailing space is upstream's, and it changes the tokenisation of the
    # last word, so it stays.
    prompt_text_token = frontend._extract_text_token(normalised + " ")
    prompt_speech_token = frontend._extract_speech_token([reference])
    speech_feat = frontend._extract_speech_feat(reference, sample_rate=_SAMPLE_RATE)
    embedding = frontend._extract_spk_embedding(reference)
    speech_token_list = [prompt_speech_token.squeeze().tolist()]
    flow_prompt_token = torch.tensor(
        speech_token_list, dtype=torch.int32
    ).to(runtime.device)

    state = (normalised, prompt_text_token, speech_token_list,
             flow_prompt_token, speech_feat, embedding)
    runtime.prompts[reference] = state
    return state


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torchaudio

    requested = (language or "").strip().lower()
    code = "zh" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"GLM-TTS speaks {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )

    # Absolute before anything else: synthesis runs with the checkout as the
    # working directory, so a relative reference path resolves against the wrong
    # root once we are inside `_in_root` and libsndfile reports it as a bare
    # "System error".
    reference = str(voice_id or "")
    if reference and reference not in _UNSPECIFIED:
        reference = os.path.abspath(reference)
    if not reference or reference in _UNSPECIFIED or not os.path.isfile(reference):
        raise RuntimeError(
            "GLM-TTS clones only — it has no preset speakers — and was given no "
            f"reference clip (voice_id={voice_id!r})"
        )
    sidecar = os.path.splitext(reference)[0] + ".txt"
    prompt_text = ""
    if os.path.isfile(sidecar):
        with open(sidecar, "r", encoding="utf-8") as handle:
            prompt_text = handle.read().strip()
    if not prompt_text:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(reference)}; GLM-TTS "
            "conditions on the reference text and an empty prompt produces "
            "mumbling, so this pair is skipped rather than recorded"
        )

    # Absolute before the working directory moves under us.
    destination = os.path.abspath(out_wav)
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    seed = digest % (2 ** 31 - 1)

    with runtime.lock, _in_root(runtime.root):
        (normalised, prompt_text_token, speech_token_list,
         flow_prompt_token, speech_feat, embedding) = _prompt_state(
            runtime, reference, prompt_text
        )
        synth_text = runtime.text_frontend.text_normalize(text)
        # A fresh cache per clip: upstream carries earlier sentences forward as
        # context, which is right for one long document and wrong for a corpus
        # of unrelated lines that happen to share a worker.
        cache = {
            "cache_text": [normalised],
            "cache_text_token": [prompt_text_token],
            "cache_speech_token": list(speech_token_list),
            "use_cache": True,
        }
        speech, _mel, _tokens, _tn = runtime.module.generate_long(
            frontend=runtime.frontend,
            text_frontend=runtime.text_frontend,
            llm=runtime.llm,
            flow=runtime.flow,
            text_info=["axory", synth_text],
            cache=cache,
            embedding=embedding,
            seed=seed,
            flow_prompt_token=flow_prompt_token,
            speech_feat=speech_feat,
            device=runtime.device,
            use_phoneme=False,
        )
        if speech is None or speech.numel() == 0:
            raise RuntimeError("GLM-TTS returned an empty waveform")
        torchaudio.save(destination, speech.detach().float().cpu(), _SAMPLE_RATE)

    return _SAMPLE_RATE
