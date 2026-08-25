"""StyleTTS2 (LibriTTS) — hand-written recipe. 40.4 hours in English.

THE RECIPE THIS REPLACES SYNTHESISED A 440 Hz SINE WAVE. The LLM-authored one
cached as `yl4579_StyleTTS2-LibriTTS.py` contained a class literally named
`MockStyleTTS2Model`, downloaded the checkpoint, ignored it, and returned three
seconds of a pure tone from `synthesize`. It passed the solver's probe — the
probe only asks for a readable file at a plausible sample rate — and was caught
one layer later by `audio.REJECT_MONOTONE`, which is why resolve pass 3 logged
"probe OK via cached_recipe (sr=22050)" and then "0 ok / 2 failed". Forty hours
of dataset were one weaker validator away from being a test tone.

`yl4579/StyleTTS2-LibriTTS` is three files: `.gitattributes`, a `config.yml` and
`epochs_2nd_00020.pth`. There is no model code, no `config.json`, and no
`model_type`, so every generic tier is hopeless by construction. The code, and
the four auxiliary checkpoints the config points at, come from the GitHub repo.

THE CHECKOUT LIVES OUTSIDE `.cache/git_src` AND THAT IS DELIBERATE.
StyleTTS2's repository root exposes `models.py`, `utils.py`, `text_utils.py`,
`losses.py`, `optimizers.py` and `meldataset.py`. `source_clone_dirs()` puts
every clone root on *every* worker's `sys.path`, so leaving it there makes
`import utils` mean StyleTTS2's utils for MARS5, Bert-VITS2 and anything else
that ships a module by that name — exactly the collision behind MARS5's
`ImportError: cannot import name 'init_weights' from 'utils'`. It is cloned to
`.cache/model_src/StyleTTS2` and put on `sys.path` only for the duration of this
recipe's own imports, in the same shape as the Amphion/MaskGCT recipe.

CWD IS LOAD-BEARING. Every path in `config.yml` is relative —
`Utils/ASR/config.yml`, `Utils/JDC/bst.t7`, `Utils/PLBERT/` — and they are
resolved by `open()` at load time, not against the config's own directory. Load
therefore runs inside the checkout under a lock, and restores the working
directory afterwards. Synthesis touches no relative path and is not serialised.

`utils.py` IS NOT IMPORTED, AND `monotonic_align` IS STUBBED. The only two
things inference needs from `utils.py` are `recursive_munch` and
`length_to_mask`, nine lines between them, copied verbatim below. Importing the
module instead would cost two real dependencies for nothing: `matplotlib`, and
`monotonic_align` — a Cython extension from a 2023 fork of resemble-ai's repo
that has to compile against the installed NumPy. `utils.py` imports
`maximum_path` from it and then immediately redefines `maximum_path` over the
top, and the only caller of either is the training-time aligner. A stub module
would be enough; not importing `utils` at all is better. `models.py`, the module
that actually matters, imports neither.

WEIGHTS_ONLY. `load_F0_models`, `load_ASR_models`, `load_plbert` and the main
checkpoint all call `torch.load(..., map_location='cpu')` with no
`weights_only`, which since torch 2.6 defaults to True and refuses these files
(they are 2023 pickles carrying more than tensors). The upstream code cannot be
changed from here, so `torch.load` is given back its old default for the
duration of `load()`, then restored. Narrow and reversible beats editing a
checkout the disk guard may delete.

VOICE CLONING, NO TRANSCRIPT. `compute_style` runs the reference clip through
the style and prosody encoders; there is no `prompt_text` anywhere, so this row
is *not* `needs_ref_text` — unlike MaskGCT, F5-TTS and Dia. A reference clip is
mandatory, though: `ref_s` is a required argument to the diffusion sampler, and
this model has no speaker table to fall back on.

alpha=0.3, beta=0.7, diffusion_steps=5 are the LibriTTS demo's values. Higher
alpha/beta let the diffusion sampler drift further from the reference speaker
towards whatever the text's prosody suggests, which is good for expressive demos
and wrong for a dataset that labels each clip with a speaker. Five steps is
where the author's own RTF table stops improving.

English only. LibriTTS is English, the phonemizer is pinned to `en-us`, and
`text_utils.symbols` is the English IPA inventory — a French sentence
phonemises to characters the token dictionary does not contain, and
`TextCleaner` drops them silently.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "munch",
    "PyYAML",
    "einops",
    "einops-exts",
    "tqdm",
    "huggingface-hub",
    # `word_tokenize` splits the phonemised string on whitespace boundaries the
    # way the model was trained; the `punkt_tab` data it needs is fetched in
    # `load()` because pip does not carry it.
    "nltk",
    # espeak-ng backend. The binary itself is a system package and is present.
    "phonemizer",
    # PLBERT is an `AlbertModel` with a hand-rolled state dict. Albert's shape
    # has not moved in years, so this follows the proven pin rather than
    # needing one of its own.
    "transformers==4.51.3",
]

# `transformers==4.51.3` cannot go in the shared venv, which is on 5.x for vLLM.
ISOLATED_ENV = True

import hashlib
import os
import subprocess
import sys
import threading

_REPO_URL = "https://github.com/yl4579/StyleTTS2.git"

# Relative to the checkout root. Distinctive enough that a directory containing
# it is unambiguously this repo, and both are needed at import time.
_MARKER = os.path.join("Modules", "diffusion", "sampler.py")

# The auxiliary checkpoints `config.yml` names. Checked up front so a clone the
# disk guard has half-eaten fails here rather than 200 MB into a GPU load.
_RESOURCES = (
    os.path.join("Utils", "ASR", "config.yml"),
    os.path.join("Utils", "ASR", "epoch_00080.pth"),
    os.path.join("Utils", "JDC", "bst.t7"),
    os.path.join("Utils", "PLBERT", "config.yml"),
    os.path.join("Utils", "PLBERT", "step_1000000.t7"),
    "models.py",
    "text_utils.py",
)

# Top-level names this checkout would otherwise shadow for the rest of the
# process. Evicted from `sys.modules` before the root goes on the path so an
# earlier `import models` from somewhere else cannot satisfy ours, and vice
# versa.
_SHADOWED = ("models", "utils", "text_utils", "losses", "optimizers",
             "meldataset", "Modules", "Utils")

# What the HF repo holds, relative to the snapshot root.
_CONFIG_IN_REPO = "Models/LibriTTS/config.yml"
_CHECKPOINT_IN_REPO = "Models/LibriTTS/epochs_2nd_00020.pth"

_SAMPLE_RATE = 24000

# The demo's values; see the docstring for why they are not tuned upward.
_ALPHA = 0.3
_BETA = 0.7
_DIFFUSION_STEPS = 5
_EMBEDDING_SCALE = 1

# The last 50 samples are a decoder artefact the author labels "weird pulse at
# the end of the model" and strips in every reference implementation.
_TAIL_SAMPLES = 50

_LANGUAGES = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Shared with the MeloTTS, TinyTTS, OpenVoice and GPT-SoVITS recipes; read-only
# from here, so no download lock is needed. The timeout bounds the fetch when
# punkt really is absent — NLTK's downloader builds its opener without one.
_NLTK_DIR = os.path.join(os.path.expanduser("~"), ".cache", "axory", "nltk_data")
_NLTK_TIMEOUT = 20.0

# One process may hold several instances of this model; chdir is per-process.
_CHDIR_LOCK = threading.RLock()


class _Runtime:
    def __init__(self, model, model_params, sampler, phonemizer, cleaner, root, device):
        self.model = model
        self.model_params = model_params
        self.sampler = sampler
        self.phonemizer = phonemizer
        self.cleaner = cleaner
        self.root = root
        self.device = device
        # `compute_style` is a mel transform plus two encoder passes; a worker
        # reuses a handful of reference clips across thousands of requests.
        self.styles: dict = {}


# ---------------------------------------------------------------------------
# Copied verbatim from the checkout's `utils.py`. See the docstring: importing
# that module costs matplotlib and a Cython build for these nine lines.
# ---------------------------------------------------------------------------

def _recursive_munch(d):
    from munch import Munch

    if isinstance(d, dict):
        return Munch((k, _recursive_munch(v)) for k, v in d.items())
    if isinstance(d, list):
        return [_recursive_munch(v) for v in d]
    return d


def _length_to_mask(lengths):
    import torch

    mask = (torch.arange(lengths.max()).unsqueeze(0)
            .expand(lengths.shape[0], -1).type_as(lengths))
    return torch.gt(mask + 1, lengths.unsqueeze(1))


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
    raise RuntimeError("no writable directory for the StyleTTS2 checkout")


def _candidates():
    yield os.environ.get("AXORY_STYLETTS2_ROOT") or ""
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.abspath(os.path.join(here, os.pardir, "model_src", "StyleTTS2"))
    yield os.path.abspath(os.path.join(os.getcwd(), ".cache", "model_src", "StyleTTS2"))
    yield os.path.join(os.path.expanduser("~"), ".cache", "axory", "model_src", "StyleTTS2")
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _MARKER)):
            yield entry


def _styletts2_root() -> str:
    """An existing checkout, or a fresh shallow clone."""
    for candidate in _candidates():
        if candidate and os.path.isfile(os.path.join(candidate, _MARKER)):
            return os.path.abspath(candidate)

    parent = _clone_parent()
    target = os.path.join(parent, "StyleTTS2")
    staging = target + ".tmp"
    if os.path.isdir(staging):
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
    # Cloned into a staging directory and renamed, so a crash mid-clone cannot
    # leave a half-checkout that the marker test above would later accept.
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


class _in_dir:
    """chdir into `path` under a lock, and put it back."""

    def __init__(self, path: str):
        self.path = path
        self.previous = ""

    def __enter__(self):
        _CHDIR_LOCK.acquire()
        self.previous = os.getcwd()
        os.chdir(self.path)
        return self

    def __exit__(self, *exc):
        try:
            os.chdir(self.previous)
        finally:
            _CHDIR_LOCK.release()
        return False


class _legacy_torch_load:
    """`torch.load(weights_only=False)` for the duration of the block.

    Four separate upstream call sites load 2023-era pickles with no
    `weights_only` argument, which torch 2.6 reads as True and rejects. Passing
    it per call is impossible from here; allow-listing the globals is a moving
    target across four checkpoints. The code being unpickled is the code we
    just cloned and are about to execute anyway.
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


def _ensure_punkt() -> None:
    """`nltk.word_tokenize` needs the punkt tables; pip does not ship them.

    Looks in the shared cache before this venv's own, so the copy the MeloTTS
    and TinyTTS recipes already unpacked counts. Otherwise `find` misses, and
    the download that follows resolves `raw.githubusercontent.com` to one of
    four anycast addresses, one of which silently drops SYNs here — worth
    avoiding for data that is already on disk, and worth bounding with a
    timeout for the case where it genuinely is not.
    """
    import socket

    import nltk

    if os.path.isdir(_NLTK_DIR) and _NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, _NLTK_DIR)

    for resource, path in (("punkt_tab", "tokenizers/punkt_tab"),
                           ("punkt", "tokenizers/punkt")):
        try:
            nltk.data.find(path)
            return
        except LookupError:
            pass
        previous = socket.getdefaulttimeout()
        socket.setdefaulttimeout(_NLTK_TIMEOUT)
        try:
            if nltk.download(resource, quiet=True):
                return
        except Exception:
            continue
        finally:
            socket.setdefaulttimeout(previous)
    raise RuntimeError(
        "nltk could not fetch punkt; StyleTTS2 tokenises the phonemised "
        "string with word_tokenize before the text cleaner sees it"
    )


def _snapshot(hf_model_id: str) -> str:
    if os.path.isdir(hf_model_id):
        return os.path.abspath(hf_model_id)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=hf_model_id,
        allow_patterns=["Models/LibriTTS/*"],
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    root = _styletts2_root()
    missing = [name for name in _RESOURCES
               if not os.path.exists(os.path.join(root, name))]
    if missing:
        raise RuntimeError(
            f"the StyleTTS2 checkout at {root} is missing {', '.join(missing)}; "
            "delete the directory and let this recipe re-clone it"
        )
    _prime_path(root)
    _ensure_punkt()

    snapshot = _snapshot(hf_model_id)
    config_path = os.path.join(snapshot, _CONFIG_IN_REPO)
    checkpoint_path = os.path.join(snapshot, _CHECKPOINT_IN_REPO)
    for path in (config_path, checkpoint_path):
        if not os.path.isfile(path):
            raise RuntimeError(f"{hf_model_id} snapshot is missing {path}")

    import yaml

    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    # `models.py` and `text_utils.py` are top-level modules of the checkout, so
    # they can only be imported with the root on the path — which `_prime_path`
    # has just arranged, and which is undone for nobody: the shadowing risk is
    # handled by the clone's location, not by removing the entry afterwards.
    from models import build_model, load_ASR_models, load_F0_models
    from text_utils import TextCleaner
    from Modules.diffusion.sampler import (ADPM2Sampler, DiffusionSampler,
                                           KarrasSchedule)
    from Utils.PLBERT.util import load_plbert

    with _in_dir(root), _legacy_torch_load():
        text_aligner = load_ASR_models(config.get("ASR_path"),
                                       config.get("ASR_config"))
        pitch_extractor = load_F0_models(config.get("F0_path"))
        plbert = load_plbert(config.get("PLBERT_dir"))

        model_params = _recursive_munch(config["model_params"])
        model = build_model(model_params, text_aligner, pitch_extractor, plbert)
        for key in model:
            model[key].eval()
            model[key].to(device)

        params = torch.load(checkpoint_path, map_location="cpu")["net"]

    # Outside the chdir: nothing below opens a relative path, and the state
    # dict is large enough that holding the lock through it would serialise
    # every instance in the process behind the slowest one.
    for key in model:
        if key not in params:
            continue
        try:
            model[key].load_state_dict(params[key])
        except Exception:
            # Checkpoints saved under DataParallel carry a `module.` prefix.
            # Upstream strips it and retries with strict=False; the same
            # fallback is kept, but a key that matches nothing is a real
            # failure and is reported rather than shrugged off.
            stripped = {k[7:]: v for k, v in params[key].items()
                        if k.startswith("module.")}
            if not stripped:
                raise RuntimeError(
                    f"the {key} weights in {os.path.basename(checkpoint_path)} "
                    f"do not fit the {key} module built from config.yml"
                )
            model[key].load_state_dict(stripped, strict=False)
        model[key].eval()

    del params

    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False,
    )

    import phonemizer

    backend = phonemizer.backend.EspeakBackend(
        language="en-us", preserve_punctuation=True, with_stress=True,
    )
    return _Runtime(model, model_params, sampler, backend, TextCleaner(),
                    root, device)


def _style(runtime, voice_id: str):
    """`ref_s` for a reference clip: style and prosody encodings, concatenated."""
    import librosa
    import torch

    if voice_id in runtime.styles:
        return runtime.styles[voice_id]

    wave, _rate = librosa.load(voice_id, sr=_SAMPLE_RATE)
    # top_db=30 is upstream's; leading and trailing silence otherwise dominates
    # the style encoding for a short clip.
    trimmed, _index = librosa.effects.trim(wave, top_db=30)
    if trimmed.size == 0:
        raise RuntimeError(f"reference clip {voice_id} is silent after trimming")

    import torchaudio

    to_mel = torchaudio.transforms.MelSpectrogram(
        n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    tensor = torch.from_numpy(trimmed).float()
    # mean=-4, std=4: the normalisation the encoders were trained under.
    mel = ((torch.log(1e-5 + to_mel(tensor).unsqueeze(0)) - (-4)) / 4).to(runtime.device)

    with torch.no_grad():
        ref_s = runtime.model.style_encoder(mel.unsqueeze(1))
        ref_p = runtime.model.predictor_encoder(mel.unsqueeze(1))
    style = torch.cat([ref_s, ref_p], dim=1)
    runtime.styles[voice_id] = style
    return style


def _tokens(runtime, text: str):
    """Phonemise, tokenise, and refuse text the symbol table cannot represent.

    `TextCleaner.__call__` catches its own `KeyError`, prints the offending
    string and drops the character. Silently dropping phonemes shortens the
    audio relative to the transcript it will be labelled with, which is the one
    failure this dataset cannot tolerate, so the mapping is done here and an
    unrepresentable phoneme is an error.
    """
    from nltk.tokenize import word_tokenize

    phonemes = runtime.phonemizer.phonemize([text.strip()])
    if not phonemes or not phonemes[0].strip():
        raise RuntimeError(f"espeak produced no phonemes for {text[:60]!r}")
    joined = " ".join(word_tokenize(phonemes[0]))

    table = runtime.cleaner.word_index_dictionary
    unknown = sorted({ch for ch in joined if ch not in table})
    if unknown:
        raise RuntimeError(
            f"phonemes {''.join(unknown)!r} are outside StyleTTS2's English "
            f"symbol table; text was {text[:60]!r}"
        )
    return [0] + [table[ch] for ch in joined]


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    tag = (language or "").strip().lower().replace("_", "-").split("-")[0]
    if tag and tag not in _UNSPECIFIED and tag not in _LANGUAGES:
        raise RuntimeError(
            f"StyleTTS2-LibriTTS is English only; asked for {language!r}"
        )

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "StyleTTS2 speaks only in a cloned voice — `ref_s` is a required "
            f"input to the diffusion sampler — and voice_id was {voice_id!r}, "
            "which is not a readable file"
        )

    ref_s = _style(runtime, candidate)
    tokens = torch.LongTensor(_tokens(runtime, text)).to(runtime.device).unsqueeze(0)

    # Seeded from the text so a resumed run regenerates the same clip: the
    # style diffusion starts from `torch.randn`, and without this a crash
    # halfway through 40 hours would silently change every clip after it.
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    generator = torch.Generator(device="cpu").manual_seed(digest % (2 ** 31 - 1))

    model = runtime.model
    with torch.no_grad():
        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(runtime.device)
        text_mask = _length_to_mask(input_lengths).to(runtime.device)

        t_en = model.text_encoder(tokens, input_lengths, text_mask)
        bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

        noise = torch.randn((1, 256), generator=generator).unsqueeze(1).to(runtime.device)
        s_pred = runtime.sampler(
            noise=noise, embedding=bert_dur, embedding_scale=_EMBEDDING_SCALE,
            features=ref_s, num_steps=_DIFFUSION_STEPS,
        ).squeeze(1)

        # The first 128 dims are the acoustic style, the rest the prosody
        # style; both are pulled back towards the reference so the clip stays
        # attributable to the speaker it is labelled with.
        ref = _ALPHA * s_pred[:, :128] + (1 - _ALPHA) * ref_s[:, :128]
        s = _BETA * s_pred[:, 128:] + (1 - _BETA) * ref_s[:, 128:]

        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)

        # A hard alignment matrix: one column per output frame, a 1 in the row
        # of the token that frame belongs to.
        alignment = torch.zeros(int(input_lengths.item()), int(pred_dur.sum().item()))
        frame = 0
        for index in range(alignment.size(0)):
            width = int(pred_dur[index].item())
            alignment[index, frame:frame + width] = 1
            frame += width
        alignment = alignment.unsqueeze(0).to(runtime.device)

        en = d.transpose(-1, -2) @ alignment
        asr = t_en @ alignment
        if runtime.model_params.decoder.type == "hifigan":
            # The HiFi-GAN decoder expects its input shifted by one frame; the
            # non-hifigan (iSTFTNet) branch does not. Upstream writes this as a
            # zeros_like/copy pair, which is what `roll`-free slicing does here.
            en = _shift_right(en)
            asr = _shift_right(asr)

        f0_pred, n_pred = model.predictor.F0Ntrain(en, s)
        out = model.decoder(asr, f0_pred, n_pred, ref.squeeze().unsqueeze(0))

    samples = out.squeeze().cpu().numpy()[..., :-_TAIL_SAMPLES]
    if samples.size == 0:
        raise RuntimeError("StyleTTS2 produced an empty waveform")
    sf.write(out_wav, samples, _SAMPLE_RATE)
    return _SAMPLE_RATE


def _shift_right(tensor):
    """`[a b c d] -> [a a b c]`, upstream's frame shift for the HiFi-GAN head."""
    import torch

    shifted = torch.zeros_like(tensor)
    shifted[:, :, 0] = tensor[:, :, 0]
    shifted[:, :, 1:] = tensor[:, :, 0:-1]
    return shifted
