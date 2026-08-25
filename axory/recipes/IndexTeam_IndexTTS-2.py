"""IndexTTS2 — hand-written recipe. 42.9 hours in Chinese and English.

THE RECIPE THIS REPLACES SYNTHESISED A 440 Hz SINE WAVE. The LLM-authored
`IndexTeam_IndexTTS-2.py` in the recipe cache downloaded nothing, loaded
nothing, and ended with `waveform = torch.sin(2 * torch.pi * 440 * t)`. Resolve
pass 3 logged "probe OK via llm_recipe (sr=22050)" for it, exactly as it did
for StyleTTS2. Both are now caught at the probe by `_reject_non_speech`, but
the forty-three hours still had to be written by hand.

`IndexTeam/IndexTTS-2` is weights only: `gpt.pth`, `s2mel.pth`, two speaker /
emotion feature banks, a BPE model, a stats tensor and a `config.yaml`. There
is no `config.json` and no `model_type`, so the pipeline and `Auto*` tiers
cannot see it at all. The code is the `index-tts` GitHub repository, and the
model needs four more checkpoints that live in three other HF repos.

THE CHECKOUT LIVES OUTSIDE `.cache/git_src`. The repository root holds
`tools/`, `tests/`, `backends/`, `assets/`, `docs/` and `examples/`, all of
which become importable top-level names for *every* worker once
`source_clone_dirs()` puts a clone root on the shared `sys.path` — the same
trap that made MARS5 import StyleTTS2's `utils`. It is cloned to
`.cache/model_src/index-tts` and added to `sys.path` only by this recipe.

PYTHON 3.10, NOT 3.12. `pyproject.toml` says `requires-python = ">=3.10,<3.12"`
and the wheel set backs that up: `wetext` and `openai-whisper`'s numba stack
both resolve cleanly on 3.10 and fight on 3.12.

THE AUXILIARY CHECKPOINTS ARE RESOLVED HERE, NOT BY `ensure_models_available`.
Upstream's helper copies w2v-BERT-2.0, the MaskGCT semantic codec, CAMPPlus and
BigVGAN — about 4 GB — into `{model_dir}/hf_cache/`, a directory the disk guard
has never heard of and will therefore never reclaim, and it decides whether to
use ModelScope by opening a socket to the outside world (`need_proxy()`) on
every load. `IndexTTS2.__init__` accepts a pre-built `aux_paths` dict precisely
so a caller can skip that, so this recipe hands it HF-cache paths: no copies,
no probe, and the semantic codec is the same `amphion/MaskGCT` blob the MaskGCT
recipe already pulls.

QwenEmotion IS NOT LOADED. `use_qwen_emo=True` (the default) instantiates a
0.6 B emotion LLM from `qwen0.6bemo4-merge/` — 1.2 GB of the repo's 5.9 GB —
whose only consumer is `infer(use_emo_text=True)`. We never pass that, so the
constructor gets `use_qwen_emo=False` and the snapshot skips the directory.
Emotion still comes from the reference clip, which is what a cloning run wants.

THE TEXT NORMALISER USES `wetext`, NOT `WeTextProcessing`. `TextNormalizer.load`
branches on `platform.system()`: Windows and macOS get `wetext`, Linux gets
`WeTextProcessing`. The Linux branch means a 161 MB `pynini` wheel and, because
the call site passes `remove_interjections=False, remove_erhua=False` with a
private `cache_dir`, a multi-minute FST tagger compile that lands *inside the
checkout* on first load — in a worker, under a load timeout, once per fresh
clone. `wetext` is a 2.9 MB pure wheel with the FSTs pre-built, and it is
upstream's own other branch rather than something invented here, so `load` is
replaced with that branch verbatim.

`num_beams` IS 1, NOT UPSTREAM'S 3. The GPT stage is the whole cost of this
model and beam search multiplies it by the beam count for a gain that is not
audible on five-second clips. At 42.9 hours the difference is days.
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
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "einops",
    "omegaconf",
    "munch",
    "safetensors",
    "sentencepiece",
    "huggingface-hub",
    "tqdm",
    "PyYAML",
    "json5",
    "accelerate",
    # `indextts/utils/tokenizer.py` does `from whisper.tokenizer import Tokenizer`
    # at module scope and `gpt/model_v2.py` imports `LANGUAGE_DICT` from it, so
    # the whisper tokeniser tables are an import-time requirement of the GPT
    # stage, not an optional ASR extra. tiktoken comes with it.
    "openai-whisper",
    "textstat",
    # `s2mel/dac/__init__.py` imports `audiotools` at module scope and
    # `length_regulator.py` imports `VectorQuantize` from that package, so the
    # length regulator — which is in the s2mel path, not an optional DAC extra —
    # drags in Descript's audio toolkit.
    "descript-audiotools==0.7.2",
    # `infer_v2.py` line 32: `from modelscope import AutoModelForCausalLM`, at
    # module scope, unconditionally. Nothing calls it once QwenEmotion is off,
    # but the import has to succeed.
    "modelscope",
    # See the docstring: upstream's non-Linux normaliser branch.
    "wetext",
    # Not optional despite being a plotting library: BigVGAN's `utils.py` does
    # `import matplotlib` at module scope to draw spectrograms, and
    # `bigvgan.py` imports `init_weights` from it, so the vocoder cannot be
    # imported without it. Same trap as GPT-SoVITS's lr_schedulers.
    "matplotlib",
    # Upstream's pin. The GPT stage vendors its own GPT-2 (`transformers_gpt2.py`)
    # but still imports `transformers.utils.model_parallel_utils`, which moved
    # in 5.x.
    "transformers==4.52.1",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.10"

# This recipe puts its own checkout on `sys.path` and needs nothing from
# `.cache/git_src`, where eight clones ship a top-level `utils.py` and five a
# `tools/`. Declaring the empty list keeps all of them out of the worker.
SOURCE_CLONES = []

_REPO_URL = "https://github.com/index-tts/index-tts.git"

# Relative to the checkout root, and unambiguous: no other repository on this
# box has this path, and it is the module `infer_v2` imports first.
_MARKER = os.path.join("indextts", "gpt", "model_v2.py")

_RESOURCES = (
    os.path.join("indextts", "infer_v2.py"),
    os.path.join("indextts", "utils", "front.py"),
    os.path.join("indextts", "s2mel", "modules", "bigvgan", "bigvgan.py"),
    os.path.join("indextts", "utils", "maskgct", "models", "codec", "kmeans",
                 "repcodec_model.py"),
)

# Top-level names the checkout root would otherwise contribute. Evicted from
# `sys.modules` before the root goes on the path so an import that already
# resolved elsewhere cannot be mistaken for ours.
_SHADOWED = ("indextts", "tools", "tests", "backends")

# What the model repo actually needs. `qwen0.6bemo4-merge/*` is deliberately
# absent; see the docstring.
_SNAPSHOT_PATTERNS = ["*.yaml", "*.pth", "*.pt", "*.model"]
_REQUIRED = (
    "config.yaml",
    "gpt.pth",
    "s2mel.pth",
    "bpe.model",
    "feat1.pt",
    "feat2.pt",
    "wav2vec2bert_stats.pt",
)

# The auxiliary checkpoints, as `IndexTTS2.__init__` wants them.
_W2V_REPO = "facebook/w2v-bert-2.0"
_CODEC_REPO = "amphion/MaskGCT"
_CODEC_FILE = "semantic_codec/model.safetensors"
_CAMPPLUS_REPO = "funasr/campplus"
_CAMPPLUS_FILE = "campplus_cn_common.bin"
_BIGVGAN_REPO = "nvidia/bigvgan_v2_22khz_80band_256x"
_BIGVGAN_FILES = ("config.json", "bigvgan_generator.pt")

# BigVGAN v2 22 kHz. Also hard-coded as `sampling_rate = 22050` in
# `infer_generator`, so there is nothing to read off the config at runtime.
_SAMPLE_RATE = 22050

# IndexTTS2's own claim, and what the BPE model covers: Mandarin and English,
# with code-switching between them.
_LANGUAGES = {"zh", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Upstream's defaults, minus the beam count. `max_text_tokens_per_segment`
# bounds one autoregressive run; five-second clips never reach it.
_NUM_BEAMS = 1
_MAX_TEXT_TOKENS_PER_SEGMENT = 120
_INTERVAL_SILENCE = 200

_IMPORT_LOCK = threading.RLock()


class _Runtime:
    def __init__(self, tts, device):
        self.tts = tts
        self.device = device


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
    raise RuntimeError("no writable directory for the index-tts checkout")


def _candidates():
    yield os.environ.get("AXORY_INDEXTTS_ROOT") or ""
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.abspath(os.path.join(here, os.pardir, "model_src", "index-tts"))
    yield os.path.abspath(os.path.join(os.getcwd(), ".cache", "model_src", "index-tts"))
    yield os.path.join(os.path.expanduser("~"), ".cache", "axory", "model_src", "index-tts")
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _MARKER)):
            yield entry


def _index_tts_root() -> str:
    """An existing checkout, or a fresh shallow clone."""
    for candidate in _candidates():
        if candidate and os.path.isfile(os.path.join(candidate, _MARKER)):
            return os.path.abspath(candidate)

    parent = _clone_parent()
    target = os.path.join(parent, "index-tts")
    staging = target + ".tmp"
    if os.path.isdir(staging):
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
    # Staged and renamed: a crash mid-clone must not leave a directory the
    # marker test above would accept on the next attempt.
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


class _legacy_torch_load:
    """`torch.load(weights_only=False)` for the duration of the block.

    `utils/checkpoint.py`, `s2mel/modules/commons.py` and three call sites in
    `infer_v2.__init__` all load 2024-era pickles with no `weights_only`
    argument, which torch 2.6 and later read as True. The pickles are the
    weights we are about to run.
    """

    def __enter__(self):
        import torch

        self.original = torch.load
        if getattr(self.original, "__axory_weights_only__", False):
            return self

        def _load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return self.original(*args, **kwargs)

        _load.__axory_weights_only__ = True
        torch.load = _load
        return self

    def __exit__(self, *exc):
        import torch

        torch.load = self.original
        return False


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def _token():
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None


def _snapshot(hf_model_id: str) -> str:
    if os.path.isdir(hf_model_id):
        root = os.path.abspath(hf_model_id)
    else:
        from huggingface_hub import snapshot_download

        root = snapshot_download(
            repo_id=hf_model_id,
            allow_patterns=_SNAPSHOT_PATTERNS,
            token=_token(),
        )
    missing = [name for name in _REQUIRED
               if not os.path.isfile(os.path.join(root, name))]
    if missing:
        # The ChatTTS lesson: a snapshot the disk guard has half-reclaimed still
        # looks like a snapshot. Fail here, with names, not 3 GB into a load.
        raise RuntimeError(
            f"{hf_model_id} snapshot at {root} is missing {', '.join(missing)}"
        )
    return root


def _aux_paths() -> dict:
    """The four checkpoints `IndexTTS2.__init__` will not download itself.

    Same shape as `ensure_models_available`'s return value, pointing into the
    shared HF cache instead of a private copy under the model directory.
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    token = _token()
    w2v_bert = snapshot_download(
        repo_id=_W2V_REPO,
        allow_patterns=["*.json", "*.safetensors"],
        token=token,
    )
    semantic_codec = hf_hub_download(
        repo_id=_CODEC_REPO, filename=_CODEC_FILE, token=token,
    )
    campplus = hf_hub_download(
        repo_id=_CAMPPLUS_REPO, filename=_CAMPPLUS_FILE, token=token,
    )
    bigvgan = snapshot_download(
        repo_id=_BIGVGAN_REPO, allow_patterns=list(_BIGVGAN_FILES), token=token,
    )
    for name in _BIGVGAN_FILES:
        if not os.path.isfile(os.path.join(bigvgan, name)):
            raise RuntimeError(f"{_BIGVGAN_REPO} snapshot is missing {name}")
    return {
        "w2v_bert": w2v_bert,
        "semantic_codec": semantic_codec,
        "campplus": campplus,
        "bigvgan": bigvgan,
    }


def _patch_normalizer(front) -> None:
    """Replace `TextNormalizer.load` with upstream's own non-Linux branch."""

    def _load(self):
        if self.zh_normalizer is not None and self.en_normalizer is not None:
            return
        from wetext import Normalizer

        self.zh_normalizer = Normalizer(remove_erhua=False, lang="zh", operator="tn")
        self.en_normalizer = Normalizer(lang="en", operator="tn")

    front.TextNormalizer.load = _load


# ---------------------------------------------------------------------------
# Recipe contract
# ---------------------------------------------------------------------------

def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    root = _index_tts_root()
    missing = [name for name in _RESOURCES
               if not os.path.exists(os.path.join(root, name))]
    if missing:
        raise RuntimeError(
            f"the index-tts checkout at {root} is missing {', '.join(missing)}; "
            "delete the directory and let this recipe re-clone it"
        )

    model_dir = _snapshot(hf_model_id)
    aux_paths = _aux_paths()

    with _IMPORT_LOCK:
        _prime_path(root)
        from indextts.utils import front as _front

        _patch_normalizer(_front)
        from indextts.infer_v2 import IndexTTS2

    with _legacy_torch_load():
        tts = IndexTTS2(
            cfg_path=os.path.join(model_dir, "config.yaml"),
            model_dir=model_dir,
            use_fp16=False,
            device=device,
            # The fused BigVGAN activation is a runtime nvcc build against the
            # installed torch. It falls back on failure, but the failure costs a
            # compile attempt per worker; the torch path is fast enough here.
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_accel=False,
            use_torch_compile=False,
            use_qwen_emo=False,
            aux_paths=aux_paths,
        )

    return _Runtime(tts, device)


def synthesize(runtime, text, out_wav, *, voice_id="default", language="Auto"):
    import torch

    tag = (language or "").strip().lower().split("-")[0].split("_")[0]
    if tag and tag not in _UNSPECIFIED and tag not in _LANGUAGES:
        raise RuntimeError(
            f"IndexTTS2 speaks {sorted(_LANGUAGES)}; asked for {language!r}"
        )

    reference = (voice_id or "").strip()
    if reference.lower() in _UNSPECIFIED or not os.path.isfile(reference):
        # There is no speaker table: the GPT conditioner, the CAMPPlus speaker
        # embedding and the s2mel style are all derived from the prompt clip.
        raise RuntimeError(
            "IndexTTS2 is a cloning model and needs a reference clip; "
            f"got voice_id={voice_id!r}"
        )

    # Same seeding idiom as the rest of the recipes: sampling is on (top_p 0.8,
    # temperature 0.8), so identical text has to give identical audio for a
    # resumed run to be able to skip work it has already uploaded.
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    torch.manual_seed(digest % (2 ** 31 - 1))

    result = runtime.tts.infer(
        spk_audio_prompt=reference,
        text=text,
        output_path=str(out_wav),
        emo_audio_prompt=None,
        emo_alpha=1.0,
        emo_vector=None,
        use_emo_text=False,
        verbose=False,
        interval_silence=_INTERVAL_SILENCE,
        max_text_tokens_per_segment=_MAX_TEXT_TOKENS_PER_SEGMENT,
        num_beams=_NUM_BEAMS,
    )
    if result is None or not os.path.isfile(str(out_wav)):
        # `infer` swallows an empty generator into `None`, which is how a
        # segmentation that produced no tokens surfaces.
        raise RuntimeError(f"IndexTTS2 produced no audio for {text[:60]!r}")
    return _SAMPLE_RATE
