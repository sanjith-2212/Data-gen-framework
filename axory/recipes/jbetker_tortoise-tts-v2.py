"""Tortoise TTS — hand-written recipe. 7.5 hours of English.

Two things decide the shape of this recipe: which of the two inference paths in
the upstream repo to take, and which transformers to pin.

THE FAST PATH, NOT THE CLASSIC ONE. `neonbjb/tortoise-tts` ships two APIs.
`tortoise/api.py` is the 2022 pipeline: draw `num_autoregressive_samples`
candidate token sequences from a 1.7 GB GPT-2, rerank them with CLVP, then run a
diffusion decoder and a UnivNet vocoder. It is where Tortoise's reputation for
quality comes from and also where its reputation for taking minutes per sentence
comes from — five checkpoints, about 4.9 GB, and an RTF well under 1 even on
this hardware. `tortoise/api_fast.py` is the maintained fork's path: the same
autoregressive model, one sample, no CLVP rerank, no diffusion, and a HiFi-GAN
decoder that reads the GPT latents directly. Two checkpoints, about 1.8 GB.

`api_fast` is what this recipe uses. 7.5 hours of audio through the diffusion
path is not a schedule this project can hold, and the fast path is upstream's
own code rather than a shortcut invented here.

That choice is also why the recipe is filed under `jbetker/tortoise-tts-v2` but
downloads from `Manmay/tortoise-tts`: `api_fast.MODELS_URLS` points at the
Manmay mirror, which is the only place `hifidecoder.pth` exists. The catalog
lists both ids as candidates for exactly this reason. The id the framework hands
`load()` is ignored, the way the Piper and MeloTTS recipes ignore theirs, because
upstream fetches by filename over plain HTTP and not through the Hub.

THE TRANSFORMERS PIN IS NOT NEGOTIABLE. `tortoise/models/stream_generator.py`
does `from transformers.generation.utils import GenerateOutput, SampleOutput,
logger` at import, and `SampleOutput` was deleted from transformers in 4.39.
`init_stream_support()` runs at `api_fast` import time and replaces
`PreTrainedModel.generate` wholesale, and `models/autoregressive.py` builds a
`GPT2PreTrainedModel` subclass around the pre-Cache-class `past_key_values`
contract and imports `transformers.utils.model_parallel_utils`. There is no
version of this that works on a modern transformers without rewriting the
sampler. `requirements.txt` says `transformers==4.31.0`; that is honoured, and
it is the reason this needs its own env and its own interpreter — 4.31 predates
Python 3.12 support, so `PYTHON_VERSION` is 3.10.

Everything else in `requirements.txt` is left unpinned. `librosa==0.9.1` wants a
numba with no wheel for anything recent; `einops==0.4.1` is four years old and
the two calls made of it have not changed. `deepspeed`, `spacy`, `nbconvert`,
`tornado` and `pydantic` are for training, the notebook and the socket server,
and none of them are imported on this path.

WHAT IS TURNED OFF.

`enable_redaction=False`. Left on, `TextToSpeech.__init__` constructs a
`Wav2VecAlignment`, which downloads `jbetker/wav2vec2-large-robust-ft-libritts-
voxpopuli` — another 1.2 GB — to find and cut text the caller wrapped in square
brackets. No transcript in this corpus contains bracketed stage directions, so
it is 1.2 GB and a second model load for a feature nothing uses.

`use_deepspeed=False`, `kv_cache=True`, `half=True`. Those are read_fast.py's own
defaults minus deepspeed, which does not build against this torch and buys
nothing over the KV cache for a single unbatched sequence.

VOICES. Tortoise is a preset model in the sheet and the repo ships 30 of them
under `tortoise/voices/`, 92 reference clips in all — Emma, Freeman, Geralt, the
LJSpeech speaker, the fifteen `train_*` speakers, and so on. That is the
diversity for this row, and it is chosen by hashing the clip text so a crashed
worker that resumes lands on the same voice rather than drifting.

`tortoise.utils.audio.load_voice` is deliberately *not* used. On a voice with no
`.pth` beside it, it caches the decoded clips by calling `save_pth` into
`.cache/git_src/tortoise-tts/tortoise/voices/<name>/`, which is a write into a
git checkout and a race between every worker that touches that voice at once.
`_voice_samples` loads the clips itself with upstream's `load_audio` and caches
the tensors in the process instead.

MODEL FILES GO TO THE AXORY CACHE. `api_fast` downloads over urllib into
`~/.cache/tortoise/models`, which the project's disk guard knows nothing about.
`TORTOISE_MODELS_DIR` is pointed at `~/.cache/axory/tortoise_models` so the 1.8 GB
sits where the rest of the out-of-band model data does.

`torch.load` IS PATCHED. Every checkpoint here is a pickled `state_dict` saved
long before torch 2.6 flipped `weights_only` to True, and upstream calls
`torch.load` with no arguments in four places. The default is restored for the
duration of the load only, and then put back — narrow on purpose, because this
env unpickles arbitrary objects out of files fetched over plain HTTP and there is
no reason to leave that open for the rest of the worker's life.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "einops",
    "inflect",
    "unidecode",
    "tqdm",
    "progressbar",
    "rotary_embedding_torch",
    "huggingface-hub",
    # See "THE TRANSFORMERS PIN IS NOT NEGOTIABLE".
    "transformers==4.31.0",
]

ISOLATED_ENV = True
# transformers 4.31 predates 3.12 support.
PYTHON_VERSION = "3.10"
SOURCE_CLONES = ["tortoise-tts"]

import contextlib
import hashlib
import os
import sys
import threading

_REPO_URL = "https://github.com/neonbjb/tortoise-tts.git"
_CLONE_NAME = "tortoise-tts"
_CLONE_PROBE = os.path.join("tortoise", "api_fast.py")

_SAMPLE_RATE = 24000

# Upstream's own reference sample rate for conditioning clips.
_VOICE_RATE = 22050

_MODELS_DIR = os.path.join(os.path.expanduser("~"), ".cache", "axory",
                           "tortoise_models")

# `tts()` asserts `text_tokens.shape[-1] < 400`. The BPE runs about four
# characters a token on English, so this is a generous guard that fails with a
# readable message before the assert does.
_MAX_TEXT_CHARS = 1200

# `max_mel_tokens=500`, and one mel token is 1/20 s.
_MAX_MEL_TOKENS = 500

# read_fast.py's defaults.
_TEMPERATURE = 0.8
_TOP_P = 0.8
_LENGTH_PENALTY = 1.0
_REPETITION_PENALTY = 2.0

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, tts, audio, voices):
        self.tts = tts
        self.audio = audio
        # voice name -> [tensor, ...]
        self.voices = voices
        self.samples: dict = {}
        self.lock = threading.Lock()


def _git_src() -> str:
    """The directory `source_clone_dirs` checks clones out into."""
    for entry in sys.path:
        marker = f"{os.sep}git_src{os.sep}"
        if marker in (entry or ""):
            return entry.split(marker)[0] + marker.rstrip(os.sep)
    return os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        "axory_src",
    )


def _ensure_clone() -> str:
    """Return the checkout root, cloning it if the framework has not."""
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            root = os.path.abspath(entry)
            break
    else:
        import subprocess

        base = _git_src()
        os.makedirs(base, exist_ok=True)
        root = os.path.join(base, _CLONE_NAME)
        if not os.path.isfile(os.path.join(root, _CLONE_PROBE)):
            print(f"  [tortoise] cloning {_REPO_URL}")
            subprocess.check_call(["git", "clone", "--depth", "1", _REPO_URL, root])
        root = os.path.abspath(root)

    if root not in sys.path:
        sys.path.insert(0, root)
    return root


@contextlib.contextmanager
def _unsafe_torch_load():
    """Restore torch's pre-2.6 `torch.load` default, for the load only.

    See "`torch.load` IS PATCHED" in the docstring.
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


def _voice_samples(runtime, name: str):
    """Decoded reference clips for one built-in voice. See "VOICES"."""
    cached = runtime.samples.get(name)
    if cached is not None:
        return cached

    paths = [p for p in runtime.voices[name] if not p.endswith(".pth")]
    if not paths:
        raise RuntimeError(f"built-in voice {name!r} has no audio clips")

    clips = [runtime.audio.load_audio(path, _VOICE_RATE) for path in sorted(paths)]
    runtime.samples[name] = clips
    return clips


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and the HiFi-GAN
    # decoder is a stack of them.
    torch.backends.mkldnn.enabled = False

    # `api_fast` fetches by filename over plain HTTP; the Hub id it is handed
    # does not enter into it. See "THE FAST PATH".
    del hf_model_id

    os.makedirs(_MODELS_DIR, exist_ok=True)
    os.environ["TORTOISE_MODELS_DIR"] = _MODELS_DIR

    _ensure_clone()

    from tortoise import api_fast
    from tortoise.utils import audio as tortoise_audio

    on_cpu = str(device).startswith("cpu")
    # The pool gives each worker one visible card, so device 0 is that card.
    target = "cpu" if on_cpu else "cuda:0"

    with _unsafe_torch_load():
        tts = api_fast.TextToSpeech(
            models_dir=_MODELS_DIR,
            # See "WHAT IS TURNED OFF".
            enable_redaction=False,
            kv_cache=True,
            use_deepspeed=False,
            # fp16 autocast, and it is guarded by `device_type="cuda"` upstream.
            half=not on_cpu,
            device=target,
        )

    voices = tortoise_audio.get_voices()
    voices.pop("cond_latent_example", None)
    if not voices:
        raise RuntimeError("the tortoise-tts checkout has no built-in voices")

    return _Runtime(tts, tortoise_audio, voices)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code not in _UNSPECIFIED:
        code = code.split("_")[0][:2]
        if code != "en":
            raise RuntimeError(f"Tortoise is English-only; asked for {language!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("Tortoise was handed empty text")
    if len(body) > _MAX_TEXT_CHARS:
        raise RuntimeError(
            f"text is {len(body)} characters; Tortoise's autoregressive model "
            f"caps at 400 BPE tokens"
        )

    digest = int(hashlib.sha256(body.encode("utf-8")).hexdigest()[:16], 16)

    # A preset model: `voice_id` names one of the built-ins when the caller has
    # an opinion, and otherwise the text picks one. Sorted so the hash lands on
    # the same voice whatever order the directory listing came back in.
    names = sorted(runtime.voices)
    requested = (voice_id or "").strip()
    if requested and requested.lower() not in _UNSPECIFIED:
        if requested not in runtime.voices:
            raise RuntimeError(
                f"Tortoise has no built-in voice {requested!r}; it has "
                f"{len(names)} of them"
            )
        name = requested
    else:
        name = names[digest % len(names)]

    samples = _voice_samples(runtime, name)

    with runtime.lock, torch.no_grad():
        wav = runtime.tts.tts(
            body,
            voice_samples=samples,
            verbose=False,
            # Derived from the text, so a resume reproduces the clip.
            use_deterministic_seed=digest % (2 ** 31),
            temperature=_TEMPERATURE,
            top_p=_TOP_P,
            length_penalty=_LENGTH_PENALTY,
            repetition_penalty=_REPETITION_PENALTY,
            max_mel_tokens=_MAX_MEL_TOKENS,
        )

    wave = np.asarray(wav.squeeze().float().cpu().numpy(), dtype=np.float32).reshape(-1)
    if wave.size == 0 or not np.isfinite(wave).all():
        raise RuntimeError(f"Tortoise produced empty or non-finite audio for voice {name}")

    sf.write(out_wav, wave, _SAMPLE_RATE)
    return _SAMPLE_RATE
