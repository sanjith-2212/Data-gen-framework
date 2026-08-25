"""Step-Audio-EditX — hand-written recipe. 52.7 hours, Chinese and English.

The solver's attempts all died on `No module named 'step_audio'`, which is not
a package that exists: the upstream project is a *script directory*, not a
library. `tts.py`, `tokenizer.py`, `utils.py`, `model_loader.py` and `config/`
sit at the repository root and import each other by bare name, so the only way
to use it is to put that root on `sys.path` — and that is exactly why the
checkout lives under `.cache/model_src/` rather than `.cache/git_src/`. A root
that exposes `config`, `utils`, `tokenizer` and `tts` as top-level modules would
poison every other recipe sharing the worker's path; `source_clone_dirs()` hands
out everything under `git_src` unless a recipe narrows it, and `SOURCE_CLONES =
[]` here plus a private clone directory is the pair that makes that safe.

The engine is vLLM, not `transformers`: `StepAudioTTS` builds an `LLM` and
samples token ids from it, then hands them to a vendored CosyVoice-300M-25Hz
vocoder. vLLM 0.27.1 lists `Step1ForCausalLM` among its supported
architectures, which is the checkpoint's `architectures` entry, so no
`trust_remote_code` gymnastics are needed. `enforce_eager=True` is deliberate:
CUDA-graph capture costs a minute or two of load time and a few hundred
megabytes per instance, and this pipeline's throughput comes from running
several instances per GPU rather than from one fast one. `gpu_memory_utilization`
is a fraction *of the whole card*, so it is the knob that decides how many
instances fit; `AXORY_STEPAUDIO_GPU_FRAC` overrides the conservative default.

Two snapshots, not one. `stepfun-ai/Step-Audio-EditX` carries the LLM weights
and the `CosyVoice-300M-25Hz/` vocoder directory that `StepAudioTTS.__init__`
joins onto the resolved model path; `stepfun-ai/Step-Audio-Tokenizer` carries
`linguistic_tokenizer.npy`, `speech_tokenizer_v1.onnx` and the FunASR paraformer
under a nested `dengcunqin/...` path that `StepAudioTokenizer` reconstructs from
its `funasr_model_id` default. Passing `model_source="local"` to both keeps the
upstream auto-detection — which will happily reach for ModelScope — out of it.

`funasr` itself is not installed: the project vendors `funasr_detach`, a fork
whose `__init__` walks and imports every submodule inside a bare `except`, so a
missing optional dependency is silent until the model class it registers turns
out to be the one you needed. The pins below are the set that leaves the
paraformer-online class registered; anything absent from them was verified to
belong to a training or diarisation path this recipe never enters.

Only `clone()` is exposed upstream — there are no preset speakers, and `edit()`
is for re-styling audio we do not have. So this model is cloning-only and wants
the reference clip's transcript, which `axory.refspeakers` leaves in a `.txt`
sidecar. Without one there is nothing sensible to put in the prompt template's
`prompt_text` slot, so the recipe refuses rather than emitting the mumble an
empty transcript produces.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — vLLM and onnxruntime-gpu do not belong in the shared venv.
    PYTHON_VERSION: "3.12", per the project's `requires-python = ">=3.12,<3.14"`.
    SOURCE_CLONES: empty; the checkout is this recipe's own, under `model_src`.
"""
from __future__ import annotations

PIP_PACKAGES = [
    # Pinned to the version proven to run on this host's sm_120 cards, and the
    # one whose registry was checked for `Step1ForCausalLM`. vLLM brings its own
    # torch, so torch is not listed separately: letting both float invites a
    # resolver backtrack that ends on a CPU-only wheel.
    "vllm==0.27.1",
    "torchaudio",
    "numpy",
    "librosa",
    "soundfile",
    "scipy",
    # `StepAudioTokenizer` runs `speech_tokenizer_v1.onnx` on
    # CUDAExecutionProvider; the CPU wheel would silently fall back and become
    # the slowest step in the clip.
    "onnxruntime-gpu",
    # `tokenizer.py` does a bare `import whisper` for the log-mel front end.
    "openai-whisper",
    # The vendored CosyVoice vocoder's config is HyperPyYAML, and its flow
    # matching stack is conformer + diffusers.
    "hyperpyyaml",
    "omegaconf",
    "conformer==0.3.2",
    "diffusers",
    "einops",
    "sentencepiece",
    "rotary-embedding-torch",
    # funasr_detach's paraformer path: feature extraction, its YAML config
    # loader, and the text side of the ASR tables.
    # `utils.py` imports both at module scope even though only `edit()` — which
    # this recipe never calls — resamples through them. The sox and ffmpeg CLIs
    # they shell out to are installed on the host.
    "sox",
    "ffmpeg-python",
    "kaldiio",
    "torch-complex",
    "editdistance",
    "humanfriendly",
    "hydra-core",
    "jieba",
    "pypinyin",
    "tensorboardX",
    "six",
    "tqdm",
    # FlashInfer shells out to `ninja` for its JIT kernels. The sampler that
    # triggered it is switched off in `load()`, but vLLM has other JIT paths and
    # a missing build tool surfaces as an opaque "Engine core initialization
    # failed", so the 300 kB wheel stays.
    "ninja",
    "huggingface-hub",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES: list[str] = []

import hashlib
import os
import subprocess
import sys
import threading
import types

_REPO_URL = "https://github.com/stepfun-ai/Step-Audio-EditX.git"
# Present in the repository root and nowhere else, so finding it means the
# checkout is complete rather than a half-finished clone.
_MARKER = "tts.py"
# Top-level names this checkout would otherwise donate to every importer.
_SHADOWED = (
    "tts", "tokenizer", "utils", "model_loader", "config", "quantization",
    "stepvocoder", "funasr_detach", "whisper_wrapper", "src",
)

_MODEL_REPO = "stepfun-ai/Step-Audio-EditX"
_TOKENIZER_REPO = "stepfun-ai/Step-Audio-Tokenizer"
# Enough of each snapshot to fail early and loudly if a download was truncated.
_MODEL_REQUIRED = (
    "config.json",
    "model.safetensors.index.json",
    "CosyVoice-300M-25Hz/cosyvoice.yaml",
    "CosyVoice-300M-25Hz/flow.pt",
    "CosyVoice-300M-25Hz/hift.pt",
)
_TOKENIZER_REQUIRED = ("linguistic_tokenizer.npy", "speech_tokenizer_v1.onnx")

_SAMPLE_RATE = 24000
_LANGUAGES = {"zh", "en"}
_MAX_MODEL_LEN = 8192
_DEFAULT_GPU_FRACTION = 0.30

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Serialises the one-time `sys.path` mutation and the imports that depend on it.
_IMPORT_LOCK = threading.Lock()


def _clone_parent() -> str:
    """`.cache/model_src`, beside the solver's own caches but not on its path."""
    here = os.path.dirname(os.path.abspath(__file__))
    # The recipe runs from `.cache/tts_recipes/`, so the repository root is two
    # levels up; when it runs from the curated source tree it is `axory/recipes`,
    # which is also two levels up. Both land in the same place.
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", "model_src")


def _candidates() -> list[str]:
    parent = _clone_parent()
    return [
        os.path.join(parent, "Step-Audio-EditX"),
        # A stray clone from an earlier run, before the move out of git_src.
        os.path.join(os.path.dirname(parent), "git_src", "Step-Audio-EditX"),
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
                # Another clone already owns the name. Dropping it is safe here
                # because nothing on this path has used it yet, and leaving it
                # would give `tts.py` somebody else's `utils`.
                del sys.modules[name]
    sys.path.insert(0, root)


def _snapshot(repo: str, required: tuple[str, ...]) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo, token=os.environ.get("HF_TOKEN") or None,
        # `assets/` is a megabyte of PNGs and a demo WAV that nothing loads.
        ignore_patterns=["assets/*", "*.md"],
    )
    missing = [name for name in required if not os.path.exists(os.path.join(path, name))]
    if missing:
        raise RuntimeError(f"{repo} snapshot is missing {', '.join(missing)}")
    return path


def _stub_funasr() -> None:
    """Satisfy a dead `import funasr` in the vendored ASR fork.

    `funasr_detach` is upstream's detached copy of FunASR, vendored precisely so
    that the real package is not a dependency — and then its `register.py` ends
    with a bare `import funasr` that nothing in the tree uses. (`from funasr
    import AutoModel` does appear, but only in `src/utils/reward_*.py` and
    `run_wer.py`, which are RL-training scoring scripts this recipe never
    touches.) Installing the real FunASR to satisfy one unused line would drag a
    second torch/torchaudio/librosa dependency set into an environment already
    holding vLLM 0.27.1, so an empty module is registered instead.
    """
    if "funasr" not in sys.modules:
        sys.modules["funasr"] = types.ModuleType("funasr")


def _force_triton_attention() -> None:
    """Inject `attention_backend="TRITON_ATTN"` into upstream's `LLM(...)` call.

    `StepAudioTTS.__init__` has a fixed signature with no `**kwargs`, so the
    argument cannot be passed down from here — but `model_loader.load_model`
    ends with `llm_kwargs.update(kwargs)`, so wrapping the `LLM` symbol that
    module imported reaches the one place that matters without editing the
    checkout. `setdefault`, so an explicit choice by a future caller wins.
    """
    import model_loader

    if getattr(model_loader.LLM, "_axory_triton", False):
        return
    original = model_loader.LLM

    def _llm(**kwargs):
        kwargs.setdefault("attention_backend", "TRITON_ATTN")
        return original(**kwargs)

    _llm._axory_triton = True
    model_loader.LLM = _llm


def _plain_chat_template(tokenizer) -> None:
    """Make `apply_chat_template(tokenize=True)` return a list of ids again.

    `_encode_audio_edit_clone_prompt` returns that call's result straight into
    `_generate`, which iterates it comparing each element to 65536. Upstream was
    written against transformers 4.x, where `return_dict` defaulted to False and
    the result was a `list[int]`. transformers 5 flipped the default, so the
    call now yields a `BatchEncoding` — and iterating a mapping gives its keys,
    which is why the failure reads "'<=' not supported between instances of
    'int' and 'str'" rather than anything about chat templates.

    Pinning transformers below 5 would be the other fix, but vLLM 0.27.1 in this
    env is built against 5.x. Restoring the old default for this one tokenizer
    is the smaller change, and it only applies when the caller did not ask.
    """
    original = tokenizer.apply_chat_template
    if getattr(original, "_axory_plain", False):
        return

    def _apply(*args, **kwargs):
        if kwargs.get("tokenize", True):
            kwargs.setdefault("return_dict", False)
        return original(*args, **kwargs)

    _apply._axory_plain = True
    tokenizer.apply_chat_template = _apply


class _Runtime:
    def __init__(self, engine, device: str):
        self.engine = engine
        self.device = device
        self.lock = threading.Lock()


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    del hf_model_id  # one checkpoint; the ids are fixed above

    root = _source_root()
    model_path = _snapshot(_MODEL_REPO, _MODEL_REQUIRED)
    tokenizer_path = _snapshot(_TOKENIZER_REPO, _TOKENIZER_REQUIRED)

    # vLLM picks its GPU from CUDA_VISIBLE_DEVICES, not from a device string;
    # the worker process already owns one card, so pin it before the engine
    # exists rather than trying to move it afterwards.
    index = str(device).split(":")[-1] if str(device).startswith("cuda") else ""
    if index.isdigit():
        os.environ["CUDA_VISIBLE_DEVICES"] = index
    # Step1 uses ALiBi-with-sqrt positional bias, which only the Triton backend
    # implements; on FlashAttention the engine core dies with "use_alibi_sqrt is
    # not supported by backend FLASH_ATTN". Upstream selects it by setting
    # VLLM_ATTENTION_BACKEND in `tts_infer.py`, but vLLM 0.27 dropped that
    # variable — it now logs "Unknown vLLM environment variable detected" and
    # picks FLASH_ATTN anyway. The replacement is the `attention_backend` engine
    # argument, and it is still set here rather than in the environment so the
    # reason travels with the value.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    # vLLM's default sampler path JIT-compiles a FlashInfer top-k/top-p kernel
    # on the first token, which needs `ninja` and several minutes of nvcc.
    # `ninja` is in PIP_PACKAGES so the compile *can* happen, but there is no
    # reason for it to: this engine runs with max_num_seqs=1, where the native
    # PyTorch sampler is not measurably slower, and a fleet of instances all
    # racing to populate `~/.cache/flashinfer` on first use is a startup hazard
    # rather than an optimisation.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    fraction = float(os.environ.get("AXORY_STEPAUDIO_GPU_FRAC", _DEFAULT_GPU_FRACTION))

    with _IMPORT_LOCK:
        _prime_path(root)
        _stub_funasr()
        from tokenizer import StepAudioTokenizer
        from tts import StepAudioTTS

        _force_triton_attention()

        audio_tokenizer = StepAudioTokenizer(tokenizer_path, model_source="local")
        engine = StepAudioTTS(
            model_path,
            audio_tokenizer,
            model_source="local",
            gpu_memory_utilization=fraction,
            max_model_len=_MAX_MODEL_LEN,
            enforce_eager=True,
            dtype="bfloat16",
            max_num_seqs=1,
        )
        _plain_chat_template(engine.tokenizer)
    return _Runtime(engine, str(device))


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    requested = (language or "").strip().lower()
    code = "zh" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"Step-Audio-EditX speaks {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )

    reference = str(voice_id or "")
    if not reference or reference in _UNSPECIFIED or not os.path.isfile(reference):
        raise RuntimeError(
            "Step-Audio-EditX clones only — it has no preset speakers — and was "
            f"given no reference clip (voice_id={voice_id!r})"
        )
    sidecar = os.path.splitext(reference)[0] + ".txt"
    prompt_text = ""
    if os.path.isfile(sidecar):
        with open(sidecar, "r", encoding="utf-8") as handle:
            prompt_text = handle.read().strip()
    if not prompt_text:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(reference)}; the clone "
            "prompt template has a slot for the reference text and an empty one "
            "produces mumbling, so this pair is skipped rather than recorded"
        )

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    torch.manual_seed(digest % (2 ** 31 - 1))

    with runtime.lock:
        audio, rate = runtime.engine.clone(reference, prompt_text, text)

    samples = audio.detach().to(torch.float32).cpu().numpy()
    if samples.ndim > 1:
        samples = samples.squeeze()
    if samples.size == 0:
        raise RuntimeError("Step-Audio-EditX returned an empty waveform")
    sf.write(out_wav, samples, int(rate or _SAMPLE_RATE))
    return int(rate or _SAMPLE_RATE)
