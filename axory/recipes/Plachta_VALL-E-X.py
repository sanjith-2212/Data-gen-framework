"""VALL-E-X — the 2023 open reproduction, revived on modern torch.

`Plachta/VALL-E-X` on the Hub is one 1.48 GB `vallex-checkpoint.pt` and an
empty README: no config, no code, no `Auto*` class. Everything that knows how
to read it lives in `Plachtaa/VALL-E-X` on GitHub, which is a research
repository rather than a package — no `setup.py`, top-level `data/`, `models/`,
`modules/`, `utils/` and `macros.py`, and file paths written relative to the
working directory. Hence `SOURCE_CLONES` and the `chdir` in `load`.

WHY chdir. `utils/generation.py` builds its tokenizer at *import* time from the
literal path `./utils/g2p/bpe_69.json`, and `preload_models` looks for the
checkpoint in `./checkpoints/`. Neither is configurable. The worker process is
this recipe's alone, so moving its working directory into the checkout is
cheap. The cost is that every relative path arriving from the framework
afterwards — `voice_id`, `out_wav` — would silently be reinterpreted against
the clone; `load` records the directory it started in and `_resolve` anchors
them back to it.

WHY NOT `prompt_making`. Upstream's reference-encoding helper imports
`openai-whisper` at module scope, transcribes the prompt when no text is given,
and writes the result to `./customs/<name>.npz` — a shared path that several
workers would race on. The reference `.txt` sidecar already has the transcript,
so the same six operations are done here against `utils.generation`'s own
already-loaded globals, into a private temp file. That drops whisper (an sdist
that would have to build numba) and the race at once.

THE CHECKPOINT COMES FROM THE HUB, NOT `wget`. `preload_models` downloads it
into `./checkpoints/` inside the checkout, where the disk guard cannot see
1.5 GB and the cache cleaner will not reclaim it. It is fetched with
`hf_hub_download` and linked into place instead, so it lives and dies with the
rest of the HF cache.

`torch.load` NEEDS UNPICKLING. The checkpoint is a full training pickle
(`{"model": ...}` plus optimizer state), and `preload_models` calls
`torch.load` with no `weights_only`. Torch flipped that default to True in 2.6,
so on this host the untouched call fails outright. It is patched for the
duration of the load and restored afterwards, rather than left patched, so
nothing else in the worker silently loses the check. This is upstream's own
first-party checkpoint from its own model card; the trust boundary is the same
one every other recipe here accepts by running the author's code at all.

`torchaudio.load` IS NEVER CALLED. `tokenize_audio` takes either a path or an
already-loaded `(wav, sr)` tuple; the tuple form is used, so torchaudio 2.11's
TorchCodec requirement never comes up — the same soundfile pattern as the rest
of the catalog.

en / zh / ja, and the reference transcript is mandatory: `generate_audio`
concatenates the prompt's *text* tokens in front of the target's, so there is
no path that conditions on audio alone. Sampling is upstream's `top_k=-100,
temperature=1` — deliberately stochastic, which is what gives a corpus of clips
from one reference any variation.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy<2",
    "soundfile",
    "huggingface_hub",
    "tokenizers",
    "encodec",
    "vocos",
    "einops",
    "scipy",
    # `models/visualizer.py` does `import matplotlib.pyplot` at module scope and
    # `models/vallex.py` imports it — inference pulls the plotting stack in.
    "matplotlib",
    # g2p: unidecode+inflect+eng_to_ipa for English, jieba+cn2an+pypinyin for
    # Mandarin, pyopenjtalk-prebuilt for Japanese.
    "unidecode",
    "inflect",
    "eng-to-ipa",
    "jieba",
    "cn2an",
    "pypinyin",
    "pyopenjtalk-prebuilt",
    # `utils/sentence_cutter.py` is imported by `utils/generation.py` even
    # though only the long-text path calls it.
    "nltk",
    "sudachipy",
    "sudachidict_core",
    "langid",
    "setuptools<81",
]

ISOLATED_ENV = True

# `pyopenjtalk-prebuilt` 0.3.0 publishes wheels up to cp311 and would otherwise
# have to compile OpenJTalk from source; 3.10 is the newest version with the
# whole dependency set on wheels.
PYTHON_VERSION = "3.10"

# The repository is not installable, and its top-level `data`/`models`/`utils`
# package names are generic enough that they must not be on any other model's
# path.
SOURCE_CLONES = ["VALL-E-X"]


import contextlib
import os
import sys
import tempfile

_WEIGHTS_REPO = "Plachta/VALL-E-X"
_CHECKPOINT = "vallex-checkpoint.pt"

_REPO_URL = "https://github.com/Plachtaa/VALL-E-X.git"
_CLONE_NAME = "VALL-E-X"
_CLONE_PROBE = os.path.join("utils", "generation.py")

# `macros.py`: vocos-encodec-24khz.
_SAMPLE_RATE = 24000

_SUPPORTED = {"en", "zh", "ja"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# `make_prompt` refuses anything over 15 s; below ~2 s there is not enough
# acoustic prompt for the NAR stage to lock onto a speaker.
_MIN_REF_SEC = 2.0
_MAX_REF_SEC = 15.0


class _Runtime:
    def __init__(self, generation, root, cwd):
        self.gen = generation
        self.root = root
        # Where the worker was before `load` moved it into the checkout. Every
        # path that arrives from the caller is relative to *this*, not to the
        # clone — see `_resolve`.
        self.cwd = cwd
        self.rate = _SAMPLE_RATE


def _resolve(runtime, path: str) -> str:
    """A caller-supplied path, read the way the caller meant it.

    `load` chdirs into the checkout because upstream hardcodes `./utils/...`
    and `./checkpoints/`. That silently reinterprets every relative path the
    framework passes in afterwards — a `work/refspk/en/x.wav` becomes a lookup
    inside the VALL-E-X clone, where it does not exist. Anchoring to the
    working directory `load` started from restores the caller's meaning without
    giving up the chdir.
    """
    candidate = (path or "").strip()
    if not candidate or os.path.isabs(candidate):
        return candidate
    return os.path.normpath(os.path.join(runtime.cwd, candidate))


def _git_src() -> str:
    """The directory `source_clone_dirs` checks clones out into."""
    for entry in sys.path:
        marker = f"{os.sep}git_src{os.sep}"
        if marker in (entry or ""):
            return entry.split(marker)[0] + marker.rstrip(os.sep)
    return os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                        "axory_src")


def _ensure_clone() -> str:
    """Return the checkout root, cloning it if the framework has not."""
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            return os.path.abspath(entry)

    import subprocess

    base = _git_src()
    os.makedirs(base, exist_ok=True)
    dest = os.path.join(base, _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        print(f"  [vallex] cloning {_REPO_URL}")
        subprocess.check_call(["git", "clone", "--depth", "1", _REPO_URL, dest])
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return os.path.abspath(dest)


@contextlib.contextmanager
def _unpickling_torch_load():
    """`weights_only=False` for the one call that needs it, then put it back."""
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


def _stage_checkpoint(root: str) -> None:
    """Link the Hub copy into `./checkpoints/` so `wget` is never reached."""
    from huggingface_hub import hf_hub_download

    target_dir = os.path.join(root, "checkpoints")
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, _CHECKPOINT)
    cached = hf_hub_download(_WEIGHTS_REPO, _CHECKPOINT)
    if os.path.lexists(target):
        # Idempotent on purpose: the second resolve pass found last pass's
        # symlink still in place, fell through to `shutil.copy2`, and died with
        # SameFileError because the link already pointed at `cached`. Anything
        # already resolving to the Hub copy is correct and stays; anything else
        # is a stale link into an evicted snapshot and gets replaced.
        try:
            if os.path.samefile(target, cached):
                return
        except OSError:
            pass
        os.unlink(target)
    try:
        os.symlink(cached, target)
    except OSError:
        # A symlink is only an optimisation; a copy is correct too, and the
        # checkout is on the same filesystem as the cache anyway.
        import shutil
        shutil.copy2(cached, target)


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and EnCodec's
    # encoder is built before anything moves to the GPU.
    torch.backends.mkldnn.enabled = False

    root = _ensure_clone()
    origin = os.getcwd()
    os.chdir(root)
    _stage_checkpoint(root)

    # `utils/generation.py` resolves its device at import and holds it in a
    # module global that `preload_models` reads. The pool gives each worker one
    # visible card, so the module's own `cuda:0` is already the right one — but
    # a CPU request has to be honoured, and being explicit costs nothing.
    import utils.generation as generation

    generation.device = torch.device(str(device) if str(device).startswith("cpu") else "cuda:0")

    with _unpickling_torch_load():
        generation.preload_models()

    if generation.model is None or generation.codec is None or generation.vocos is None:
        raise RuntimeError("VALL-E-X preload_models left one of model/codec/vocos unset")

    return _Runtime(generation, root, origin)


def _reference(runtime, voice_id: str):
    """`(samples, sample_rate, transcript)` for the reference clip."""
    import soundfile as sf

    candidate = _resolve(runtime, voice_id)
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            f"VALL-E-X clones from a reference clip; voice_id was {voice_id!r}, "
            "which is not a readable file"
        )
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"no transcript beside {os.path.basename(candidate)} — VALL-E-X "
            "prepends the prompt's text tokens and has no ASR to recover them"
        )
    with open(sidecar, encoding="utf-8") as handle:
        transcript = handle.read().strip()
    if not transcript:
        raise RuntimeError(f"{os.path.basename(sidecar)} is empty")

    samples, rate = sf.read(candidate, dtype="float32", always_2d=True)
    seconds = len(samples) / float(rate or 1)
    if not _MIN_REF_SEC <= seconds <= _MAX_REF_SEC:
        # Not trimmed: the transcript has to describe the whole clip, and
        # shortening the audio without shortening the text would put the AR
        # stage's prompt out of correspondence with its own tokens.
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"VALL-E-X wants {_MIN_REF_SEC:.0f}-{_MAX_REF_SEC:.0f}s"
        )
    return samples, int(rate), transcript


@contextlib.contextmanager
def _prompt_npz(runtime, code: str, voice_id: str):
    """Upstream's `.npz` prompt, built in a private temp file.

    Mirrors `make_prompt` exactly — EnCodec tokens transposed the same way, the
    transcript wrapped in the same language tokens, the same collater — minus
    the whisper import and the shared `./customs/` output path.
    """
    import numpy as np
    import torch

    generation = runtime.gen
    samples, rate, transcript = _reference(runtime, voice_id)

    wav = torch.from_numpy(samples.T)          # (T, C) -> (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    peak = wav.abs().max()
    if peak > 1:
        wav = wav / peak

    from data.tokenizer import tokenize_audio
    from macros import lang2code, lang2token

    encoded = tokenize_audio(generation.codec, (wav, rate))
    audio_tokens = encoded[0][0].transpose(2, 1).cpu().numpy()

    token = lang2token[code]
    phonemes, _ = generation.text_tokenizer.tokenize(text=f"{token}{transcript}{token}".strip())
    if not phonemes:
        raise RuntimeError(f"the g2p produced no phonemes for the {code} reference transcript")
    text_tokens, _ = generation.text_collater([phonemes])

    handle, path = tempfile.mkstemp(prefix="vallex_prompt_", suffix=".npz")
    os.close(handle)
    try:
        np.savez(path, audio_tokens=audio_tokens, text_tokens=text_tokens,
                 lang_code=lang2code[code])
        yield path
    finally:
        try:
            os.unlink(path)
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
            f"VALL-E-X covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("VALL-E-X was handed empty text")

    # `load` moved the working directory into the checkout, so this has to be
    # anchored to where the caller was standing rather than to `os.getcwd()`.
    destination = _resolve(runtime, out_wav)

    with _prompt_npz(runtime, code, voice_id) as prompt, torch.inference_mode():
        # `generate_audio` adds the language tokens around `body` itself, so it
        # is passed raw. `accent="no-accent"` keeps the prompt's own language.
        produced = runtime.gen.generate_audio(
            body, prompt=prompt, language=code, accent="no-accent"
        )

    result = np.asarray(produced, dtype=np.float32).squeeze()
    if result.ndim > 1:
        result = result[0]
    if result.size < runtime.rate // 20:
        raise RuntimeError(
            f"VALL-E-X returned {result.size} samples for {len(body)} characters"
        )

    sf.write(destination, result, runtime.rate)
    if not os.path.isfile(destination) or os.path.getsize(destination) < 1024:
        raise RuntimeError("VALL-E-X wrote no usable audio")
    return runtime.rate
