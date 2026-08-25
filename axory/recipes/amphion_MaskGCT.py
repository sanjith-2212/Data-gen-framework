"""MaskGCT — hand-written recipe. 42.9 hours in English and Chinese.

The generated recipe for this row is fiction: it calls `torch.load` on files
that are `.safetensors`, and it invents a `MaskGCT` class that does not exist in
any package. There is no package. `amphion/MaskGCT` is six loose `.safetensors`
files with no modelling code and no `config.json`, and the code that assembles
them lives in `models/tts/maskgct/` of the Amphion research repo.

WHAT THE MODEL IS. A two-stage non-autoregressive system, which is why it needs
seven separate modules rather than one checkpoint. Text and the reference clip's
semantic tokens go into a masked-diffusion transformer (`t2s_model`) that emits
target semantic tokens; a second pair of diffusion transformers (`s2a_model`,
one-layer then full) turns those into twelve residual-VQ acoustic codes; an
Amphion codec decoder renders 24 kHz audio. The semantic tokens themselves come
from layer 17 of `facebook/w2v-bert-2.0`, standardised by mean/var statistics
that ship as a `.pt` in the repo, and quantised by a RepCodec.

THE REPO IS CLONED BY THIS RECIPE, DELIBERATELY OUTSIDE `git_src`.
`source_clone_dirs()` puts every checkout under `.cache/git_src/` on *every*
worker's `sys.path`, and Amphion's root directory is `models/`, `modules/`,
`utils/`, `text/`, `processors/`, `bins/` — six of the most collidable top-level
names in Python. Dropping it in there would shadow those names for all forty
other checkouts, which is exactly the failure mode that broke MARS5 (it picked
up a different repo's `utils.py`). So the clone lives in `.cache/model_src/`,
this recipe is the only thing that knows about it, and `load()` puts it at
`sys.path[0]` for its own worker only — after evicting any `models`/`utils`/
`text` a neighbouring checkout got in first.

EVERY PATH IN THE G2P FRONT-END IS RELATIVE TO THE CURRENT DIRECTORY, and they
are read at *import* time, not at call time: the phoneme vocabulary, the English
lexicon, the Chinese lexicon, the bopomofo tables and the polyphonic-character
ONNX model are all opened as `./models/tts/maskgct/...` while the module body
runs. `mandarin.py` does not even raise when one is missing — it prints and
calls `exit()`, which would take the worker with it. So the import happens under
a chdir into the clone root, guarded by a process-wide lock, and the four
resources are checked first so a missing one is a readable exception. Nothing at
inference time is path-relative, so `synthesize` does not pay for any of this.

THE REFERENCE TRANSCRIPT IS MANDATORY, hence `needs_ref_text=True` in the
catalog. `text2semantic` phonemises the prompt and, when the caller does not
give an explicit duration, divides by the length of that phoneme sequence to
predict how long the output should be — an empty transcript is a
ZeroDivisionError, and a wrong one silently produces audio of the wrong length.
The duration is left to that rule rather than estimated here, because computing
it ourselves would mean running the g2p front-end twice per clip (in Chinese
that is a BERT pass through ONNX), and the framework already measures every
finished clip and routes an implausible one to `_rejected/`.

THE `transformers` PIN IS LOAD-BEARING AND IT IS NOT THE USUAL ONE. Both
diffusion transformers subclass `LlamaDecoderLayer` and call `self.self_attn`
with `position_ids`. Transformers 4.48 removed that argument — RoPE moved out of
the attention module and `position_embeddings` became mandatory — so anything at
or above 4.48, including the 4.51.3 used by the other isolated recipes here,
fails with a `TypeError` deep inside the first forward pass. 4.46.3 is the last
release that still accepts `position_ids` (it warns), and it is four minor
versions newer than the 4.41.2 Amphion pins, which matters when the host torch
is as new as this one's.

LANGUAGES. Trained on Emilia: English, Chinese, German, French, Japanese and
Korean, which is exactly the set the bundled tokenizer has espeak backends for.
The plan only asks for English and Chinese.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "tqdm",
    "einops",
    "safetensors",
    "huggingface-hub",
    # `utils/util.py`, which `maskgct_utils` imports for `load_config`.
    "json5",
    "ruamel.yaml",
    # And `utils/util.py` in turn imports `utils/hparam.py`, a vendored copy of
    # TensorFlow 1's `HParams` that still does `import six` at module scope.
    # Nothing else in the chain pulls it in — `six` used to arrive incidentally
    # as a transitive dependency of half of PyPI and no longer does, which is how
    # resolve pass 5 lost this row on a two-line import three levels below the
    # thing the recipe actually wanted.
    "six",
    # The g2p front-end. `phonemizer` drives the system espeak-ng shared
    # library; `onnxruntime` runs the polyphonic-character BERT that disambiguates
    # Chinese readings; the rest are the per-language cleaners.
    "phonemizer",
    "onnxruntime",
    "unidecode",
    "inflect",
    "cn2an",
    "pypinyin",
    "jieba",
    "LangSegment",
    # Japanese and Korean are imported unconditionally by the tokenizer even for
    # an English clip. `pyopenjtalk` has no wheel and needs cmake on the host.
    "pyopenjtalk>=0.4.1",
    "pykakasi",
    # See "THE `transformers` PIN IS LOAD-BEARING".
    "transformers==4.46.3",
]

ISOLATED_ENV = True

import contextlib
import fcntl
import hashlib
import os
import subprocess
import sys
import threading

_REPO_URL = "https://github.com/open-mmlab/Amphion.git"

# Distinctive enough to identify the checkout, unlike its top-level directories.
_MARKER = os.path.join("models", "tts", "maskgct", "maskgct_utils.py")

_CONFIG = os.path.join("models", "tts", "maskgct", "config", "maskgct.json")

# Read at import time by the g2p modules, relative to the current directory.
# `mandarin.py` calls `exit()` rather than raising when one is absent.
_RESOURCES = (
    os.path.join("models", "tts", "maskgct", "ckpt", "wav2vec2bert_stats.pt"),
    os.path.join("models", "tts", "maskgct", "g2p", "g2p", "vocab.json"),
    os.path.join("models", "tts", "maskgct", "g2p", "utils", "mls_en.json"),
    os.path.join("models", "tts", "maskgct", "g2p", "sources", "chinese_lexicon.txt"),
    os.path.join("models", "tts", "maskgct", "g2p", "sources", "g2p_chinese_model",
                 "polychar.txt"),
)

# Top-level names Amphion owns that other checkouts on the shared path also
# claim. Evicted before the import so `models.tts.maskgct` resolves here.
_SHADOWED = ("models", "modules", "utils", "processors", "text", "bins")

# `hf_hub_download` filenames, in the order `maskgct_inference.py` loads them.
_CHECKPOINTS = {
    "semantic_codec": "semantic_codec/model.safetensors",
    "codec_encoder": "acoustic_codec/model.safetensors",
    "codec_decoder": "acoustic_codec/model_1.safetensors",
    "t2s_model": "t2s_model/model.safetensors",
    "s2a_1layer": "s2a_model/s2a_model_1layer/model.safetensors",
    "s2a_full": "s2a_model/s2a_model_full/model.safetensors",
}

# The codec decoder's rate. Not configurable.
_SAMPLE_RATE = 24000

# Emilia's six. Anything else has no espeak backend in the bundled tokenizer.
_LANGUAGES = {"en", "zh", "de", "fr", "ja", "ko"}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# `os.chdir` is process-wide, so the import has to be serialised against any
# other thread in this worker that might be loading at the same time.
_CHDIR_LOCK = threading.RLock()


class _Runtime:
    def __init__(self, pipeline, root):
        self.pipeline = pipeline
        self.root = root
        self.sample_rate = _SAMPLE_RATE


@contextlib.contextmanager
def _exclusive(path: str):
    """A cross-process lock, for the clone that two workers may both want."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = open(path, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


@contextlib.contextmanager
def _in_dir(path: str):
    with _CHDIR_LOCK:
        previous = os.getcwd()
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(previous)


def _clone_parent() -> str:
    """Where a clone would go: beside the recipe cache, not inside `git_src`."""
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    if os.path.basename(parent) == ".cache":
        return os.path.join(parent, "model_src")
    return os.path.join(os.path.expanduser("~"), ".cache", "axory", "model_src")


def _candidates() -> list:
    seen = []
    override = os.getenv("AXORY_AMPHION_ROOT")
    if override:
        seen.append(override)
    seen.append(os.path.join(_clone_parent(), "Amphion"))
    seen.append(os.path.join(os.getcwd(), ".cache", "model_src", "Amphion"))
    seen.append(os.path.join(os.path.expanduser("~"), ".cache", "axory",
                             "model_src", "Amphion"))
    seen.extend(entry for entry in sys.path if entry)
    return seen


def _amphion_root() -> str:
    for entry in _candidates():
        if os.path.isfile(os.path.join(entry, _MARKER)):
            return os.path.abspath(entry)

    parent = _clone_parent()
    target = os.path.join(parent, "Amphion")
    with _exclusive(os.path.join(parent, ".Amphion.lock")):
        # Re-checked inside the lock: the worker that was holding it was very
        # likely cloning the thing we are about to clone.
        if os.path.isfile(os.path.join(target, _MARKER)):
            return os.path.abspath(target)

        staging = os.path.join(parent, f".Amphion.{os.getpid()}.tmp")
        subprocess.run(["rm", "-rf", staging], check=False)
        # Blobless past 2 MB: the working tree is what matters and the history
        # of a research monorepo is not worth the gigabytes. `--depth 1` alone
        # still drags every checked-out blob, which here is 282 MB and fine.
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:limit=2m",
             _REPO_URL, staging],
            check=True,
        )
        if not os.path.isfile(os.path.join(staging, _MARKER)):
            raise RuntimeError(
                f"cloned {_REPO_URL} but {_MARKER} is not in it; the MaskGCT "
                "sources have moved"
            )
        os.replace(staging, target)

    return os.path.abspath(target)


def _prime_path(root: str) -> None:
    """Make `root` win the top-level names it shares with other checkouts."""
    for name in _SHADOWED:
        module = sys.modules.get(name)
        if module is None:
            continue
        origin = list(getattr(module, "__path__", None) or [])
        if not any(os.path.abspath(entry).startswith(root) for entry in origin):
            del sys.modules[name]
    if sys.path and os.path.abspath(sys.path[0]) == root:
        return
    while root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)


def _repair_langsegment() -> None:
    """Import `LangSegment` past its own broken `__init__.py`.

    `langsegment` has exactly one release on PyPI, 0.2.0, and that wheel is
    internally inconsistent: `__init__.py` re-exports `setLangfilters` and
    `getLangfilters`, which only exist in a later revision of the project, while
    the bundled `LangSegment.py` is the earlier one that spells them `setfilters`
    and `getfilters`. So `import LangSegment` raises `ImportError` on a clean
    install, always, and takes MaskGCT's g2p front-end down with it — the second
    thing resolve pass 5 died on here, one layer below the missing `six`.

    Nothing can be pinned around it: 0.2.0 is the only version there is. The
    package is therefore assembled by hand — the inner module loaded from its
    file, and a synthetic parent given its public names — which leaves
    `__init__.py` unexecuted and unneeded. Amphion calls `setfilters` and
    `getTexts`, both of which the shipped module really does have; the two names
    that do not exist are only ever imported, never called.

    Not a filesystem repair: rewriting `__init__.py` in site-packages would be
    undone by the next `pip install` in that env and invisible when it was not.
    """
    import importlib.util
    import types

    if "LangSegment" in sys.modules:
        return
    try:
        import LangSegment  # noqa: F401
    except ImportError:
        pass
    else:
        return

    spec = importlib.util.find_spec("LangSegment")
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    if not locations:
        raise RuntimeError(
            "LangSegment is importable neither normally nor as a package "
            "directory; MaskGCT's g2p front-end needs it"
        )
    root = locations[0]
    source = os.path.join(root, "LangSegment.py")
    if not os.path.isfile(source):
        raise RuntimeError(f"no LangSegment.py under {root}")

    package = types.ModuleType("LangSegment")
    package.__path__ = [root]
    package.__version__ = "0.2.0"
    # Registered before the inner module executes, because the inner module is
    # named as a submodule of it and the import machinery looks the parent up.
    sys.modules["LangSegment"] = package
    try:
        inner_spec = importlib.util.spec_from_file_location(
            "LangSegment.LangSegment", source
        )
        inner = importlib.util.module_from_spec(inner_spec)
        sys.modules["LangSegment.LangSegment"] = inner
        inner_spec.loader.exec_module(inner)
    except Exception:
        sys.modules.pop("LangSegment", None)
        sys.modules.pop("LangSegment.LangSegment", None)
        raise
    for name in dir(inner):
        if not name.startswith("_"):
            setattr(package, name, getattr(inner, name))


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    _repair_langsegment()
    root = _amphion_root()
    for relative in _RESOURCES:
        if not os.path.isfile(os.path.join(root, relative)):
            raise RuntimeError(
                f"the Amphion checkout at {root} is missing {relative}, which "
                "the MaskGCT front-end reads while importing"
            )
    _prime_path(root)

    from huggingface_hub import hf_hub_download

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    weights = {
        name: hf_hub_download(hf_model_id, filename=filename, token=token)
        for name, filename in _CHECKPOINTS.items()
    }

    target = torch.device(device if str(device).startswith("cuda") else "cpu")

    # Everything below reads `./models/tts/maskgct/...` off the current
    # directory; see the docstring.
    with _in_dir(root):
        import safetensors.torch
        from models.tts.maskgct.maskgct_utils import (
            MaskGCT_Inference_Pipeline,
            build_acoustic_codec,
            build_s2a_model,
            build_semantic_codec,
            build_semantic_model,
            build_t2s_model,
        )
        from utils.util import load_config

        cfg = load_config(os.path.join(root, _CONFIG))

        semantic_model, semantic_mean, semantic_std = build_semantic_model(target)
        semantic_codec = build_semantic_codec(cfg.model.semantic_codec, target)
        codec_encoder, codec_decoder = build_acoustic_codec(
            cfg.model.acoustic_codec, target
        )
        t2s_model = build_t2s_model(cfg.model.t2s_model, target)
        s2a_1layer = build_s2a_model(cfg.model.s2a_model.s2a_1layer, target)
        s2a_full = build_s2a_model(cfg.model.s2a_model.s2a_full, target)

        modules = {
            "semantic_codec": semantic_codec,
            "codec_encoder": codec_encoder,
            "codec_decoder": codec_decoder,
            "t2s_model": t2s_model,
            "s2a_1layer": s2a_1layer,
            "s2a_full": s2a_full,
        }
        for name, module in modules.items():
            # `strict=True` is the default and does raise on a key mismatch,
            # but the message names only the class, and six modules share three
            # classes here. The re-raise says which checkpoint it was.
            try:
                safetensors.torch.load_model(module, weights[name])
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{_CHECKPOINTS[name]} does not fit {name}: {exc}"
                ) from exc

        pipeline = MaskGCT_Inference_Pipeline(
            semantic_model,
            semantic_codec,
            codec_encoder,
            codec_decoder,
            t2s_model,
            s2a_1layer,
            s2a_full,
            semantic_mean,
            semantic_std,
            target,
        )

    return _Runtime(pipeline, root)


def _prompt_text(clip_path: str) -> str:
    sidecar = os.path.splitext(clip_path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        return ""
    with open(sidecar, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf
    import torch

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"MaskGCT was trained on {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "MaskGCT clones from a reference clip; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    prompt = _prompt_text(candidate)
    if not prompt:
        raise RuntimeError(
            f"MaskGCT needs the reference transcript and {candidate} has no "
            ".txt sidecar; it phonemises the prompt and divides by the length "
            "of the result to predict the target duration"
        )

    # Both diffusion stages sample. Seeding from the text means a run that is
    # resumed after a crash regenerates the clip it lost identically, rather
    # than producing a second, different take of the same sentence.
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    torch.manual_seed(digest % (2 ** 31 - 1))

    # `maskgct_inference` returns the target audio only; the prompt it prepends
    # in semantic space is decoded separately and discarded inside.
    audio = runtime.pipeline.maskgct_inference(
        candidate, prompt, text, code, code, target_len=None,
    )

    samples = np.asarray(audio, dtype="float32").reshape(-1)
    if samples.size == 0:
        raise RuntimeError("MaskGCT produced an empty waveform")

    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
