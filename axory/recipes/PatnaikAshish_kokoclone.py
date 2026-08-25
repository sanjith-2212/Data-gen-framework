"""KokoClone — Kokoro-ONNX speaking, Kanade wearing the reference speaker's voice.

Not a checkpoint with a config, which is why every automated tier bounced off
it: `config.json` says `{"model_type": "kokoclone"}` and nothing in
`transformers` has heard of that. The repo is a *program* — `core/cloner.py`,
`core/chunked_convert.py`, `inference.py` — plus two ONNX exports of
`hexgrad/Kokoro-82M` and two voice packs. So this recipe does what a reader of
the repo would: put the snapshot on `sys.path`, import `core.cloner.KokoClone`,
and call `generate`.

TWO MODELS IN A ROW. Kokoro (82M, ONNX, CPU) synthesises the sentence in one of
its own preset voices, and then Kanade — `frothywater/kanade-12.5hz`, a torch
speech tokeniser with a matching vocoder — converts that waveform to the
reference speaker. The row is `voice="clone"` because of the second stage; the
first stage's voice is a *source prosody*, not the identity that comes out.
Neither model is fetched by the other, and the Kanade pair is not in the
kokoclone repo at all.

THREE PATCHES, ALL OF THEM ABOUT WHERE FILES LAND. `_ensure_file` and
`_get_vocab_config` call `hf_hub_download(..., local_dir=".")` and then
`os.path.exists("model/kokoro.onnx")`, i.e. everything is relative to the
current working directory. A worker's cwd is the repository root, so upstream's
version would write `model/` and `voice/` into the checkout, would re-download
per working directory rather than per machine, would be invisible to the disk
guard that evicts weights when the volume fills, and — with several instances of
this row running at once — would have two processes writing the same 300 MB file
through the same path. Both methods are replaced with plain `hf_hub_download`
calls, which put the identical files in the shared HF cache and are safe to race.

THE SPANISH VOICE IS UPSTREAM'S BUG, and it is worth naming because it is silent.
`_get_config` maps `es` to `im_nicola` — the *Italian* male voice, copied from
the `it` branch two lines above. Kokoro's voice packs are per-language style
vectors; driving Spanish phonemes with an Italian one gives Spanish spoken with
an Italian accent, which no validator here can see. The pack ships `ef_dora`,
`em_alex` and `em_santa`; this recipe uses those. See `_VOICES`.

WHICH ALSO GETS THE ROW OFF ONE VOICE. Upstream picks exactly one Kokoro voice
per language, so all 57.6 hours would be spoken with a single prosody before
conversion. The reference clip varies the *identity*, but the rhythm, stress and
pacing all come from the source, and 57.6 hours of one cadence is a dataset
artifact. `_VOICES` lists every voice the pack has for each language with
upstream's first, and `_voice_for` picks by a hash of the text so a resume
reproduces the same assignment. Any name the loaded pack does not actually
contain falls back to upstream's.

`vram_fraction` IS NOT LOAD-BEARING HERE, despite `chunked_convert`'s docstring
being mostly about it. That module takes `min(vram_budget, rope_safe_chunk)`, and
`rope_safe_chunk` is a fixed 8.9 s ceiling from the mel decoder's precomputed
RoPE table. This corpus's clips top out at 11 s, so the source is one or two
chunks whatever the VRAM arithmetic says, and running several instances per GPU
does not make them fight over the chunk size.

Japanese pulls a UniDic dictionary (a few hundred MB into the venv) on its first
call, via a `python -m unidic download` subprocess inside `_get_config`. That is
upstream's own lazy fix for a missing dependency and it happens once per venv;
it is noted here because it is a download the disk guard does not know about.
"""
# `misaki-fork` is the G2P for everything except English (which kokoro-onnx
# phonemises itself) and its extras are per-language: `en` for the fallback
# callable that handles Latin script inside CJK text, `ja` and `zh` for the two
# G2Ps that are real Python rather than espeak. `kanade-tokenizer` is a git
# dependency with no PyPI release — that is upstream's own requirements line.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "soundfile",
    "numpy",
    "huggingface_hub",
    "kokoro-onnx",
    "misaki-fork[en,ja,zh]",
    "git+https://github.com/frothywater/kanade-tokenizer",
]

# `kokoro-onnx` wants numpy>=2 and the shared venv is a fixed torch/transformers
# world; `misaki-fork[ja]` drags spacy and pyopenjtalk in behind it.
ISOLATED_ENV = True

# Pinned from both sides, and there is exactly one version left: `misaki-fork`
# caps at <3.13, `kanade-tokenizer` requires >=3.12, and `kokoro-onnx` wants
# >=3.10. Upstream's requirements.txt names no interpreter and the combination
# only resolves on 3.12.
PYTHON_VERSION = "3.12"

# The repo's own `core/` package goes on the path in `load()`; nothing comes
# from `.cache/git_src`, and leaving this unset would put ~60 checkouts in front
# of it — several of which ship a top-level `core/`.
SOURCE_CLONES = []


import hashlib
import os
import sys

_DEFAULT_REPO = "PatnaikAshish/kokoclone"

# The voice-conversion half. Upstream's default, and the only checkpoint the
# `kanade_tokenizer` API is published against.
_KANADE_MODEL = "frothywater/kanade-12.5hz"

# Where the zh/ja vocabulary comes from — a third repo, named only inside
# `_get_vocab_config`'s download call.
_ZH_VOCAB_REPO = "hexgrad/Kokoro-82M-v1.1-zh"
_ZH_VOCAB_FILE = "config.json"

# Only the Python is needed from the snapshot; `_ensure_file` fetches the two
# ONNX exports and the two voice packs on demand, and pulling all four here
# would cost ~700 MB for a run that touches one language.
_CODE_PATTERNS = ["*.py", "core/*.py"]

# Every voice each language's pack actually contains, upstream's choice first.
# `zh` reads from `voices-v1.1-zh.bin` (100 voices, numbered); the rest read from
# `voices-v1.0.bin`. `es` is the corrected entry — see the docstring.
_VOICES = {
    "en": ("af_bella", "af_heart", "af_nicole", "am_michael", "am_adam",
           "bf_emma", "bm_george"),
    "hi": ("hf_alpha", "hf_beta", "hm_omega", "hm_psi"),
    "fr": ("ff_siwis",),
    "it": ("im_nicola", "if_sara"),
    "es": ("ef_dora", "em_alex", "em_santa"),
    "pt": ("pf_dora", "pm_alex", "pm_santa"),
    "ja": ("jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"),
    "zh": ("zf_001", "zf_002", "zf_003", "zf_004", "zf_005",
           "zm_095", "zm_096", "zm_097", "zm_098"),
}

_SUPPORTED = set(_VOICES)

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, cloner, sample_rate):
        self.cloner = cloner
        self.sample_rate = sample_rate
        # Voice names read out of each language's pack file, keyed by language.
        # Filled on that language's first call — see `_pack_voices`.
        self.available: dict = {}


def _patch_file_resolution(cls) -> None:
    """Replace the two cwd-relative download helpers. See the docstring."""
    from huggingface_hub import hf_hub_download

    def _ensure_file(self, folder, filename):
        return hf_hub_download(repo_id=self.hf_repo, filename=f"{folder}/{filename}")

    def _get_vocab_config(self, lang):
        if lang in {"zh", "ja"}:
            return hf_hub_download(repo_id=_ZH_VOCAB_REPO, filename=_ZH_VOCAB_FILE)
        import importlib.resources

        return str(importlib.resources.files("kokoro_onnx").joinpath("config.json"))

    cls._ensure_file = _ensure_file
    cls._get_vocab_config = _get_vocab_config


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import snapshot_download

    # Kokoro runs on ONNX Runtime's CPU provider and Kanade's mel decoder is a
    # stack of wide convolutions; this host SIGFPEs on those through mkldnn.
    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    code = snapshot_download(repo_id=repo, allow_patterns=_CODE_PATTERNS)
    # Front of the path, not the back: `core` is a common enough package name
    # that being second would mean importing someone else's.
    if code not in sys.path:
        sys.path.insert(0, code)

    from core.cloner import KokoClone

    _patch_file_resolution(KokoClone)

    # `__init__` autodetects CUDA and ignores whatever it is handed, so the
    # device the pool assigned is applied afterwards rather than argued about.
    # Inside a worker `CUDA_VISIBLE_DEVICES` is already one GPU, so `cuda` and
    # `cuda:0` are the same device.
    cloner = KokoClone(kanade_model=_KANADE_MODEL, hf_repo=repo)

    target = torch.device(device if str(device).startswith("cuda")
                          and torch.cuda.is_available() else "cpu")
    if cloner.device != target:
        cloner.kanade = cloner.kanade.to(target)
        cloner.vocoder = cloner.vocoder.to(target)
        cloner.device = target

    return _Runtime(cloner, int(cloner.sample_rate))


def _pack_voices(runtime, language: str, voices_file: str) -> set:
    """The voice names actually inside this language's pack.

    Read from the `.bin` — which is an `npz` — rather than from the loaded
    `Kokoro` object, because the pack is not opened until *after* `_get_config`
    has already had to name a voice. `np.load` reads the archive directory and
    not the 28 MB of style vectors behind it, and the result is cached per
    language, so this costs one file-header read per worker.

    An empty set means "could not tell", and the caller then trusts `_VOICES`.
    """
    if language in runtime.available:
        return runtime.available[language]

    names: set = set()
    try:
        import numpy as np

        with np.load(voices_file) as pack:
            names = set(pack.files)
    except Exception as exc:  # noqa: BLE001 - the fallback below is the point
        print(f"  [kokoclone] could not read voice pack {voices_file}: {exc}")
    runtime.available[language] = names
    return names


def _voice_for(runtime, language: str, text: str, voices_file: str) -> str:
    """A stable per-text pick from this language's voices.

    Hashed rather than counted so a resume, a retry and a re-run all give the
    same clip the same source prosody; `sha1` because it is in the standard
    library and the distribution only has to be even, not unguessable.
    """
    options = _VOICES[language]
    available = _pack_voices(runtime, language, voices_file)
    if available:
        usable = tuple(name for name in options if name in available)
        if not usable:
            # The pack has been re-cut under names this file does not know.
            # Anything here would be a guess, so fail loudly rather than hand
            # `kokoro.create` a name that raises a bare KeyError.
            raise RuntimeError(
                f"none of KokoClone's {language} voices ({', '.join(options)}) "
                f"are in {os.path.basename(voices_file)}"
            )
        options = usable
    index = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
    return options[index % len(options)]


def _reference(voice_id: str) -> str:
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "KokoClone's whole second stage is voice conversion onto a "
            f"reference speaker, and voice_id was {voice_id!r}, which is not a "
            "readable clip"
        )
    return candidate


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = "en"
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"KokoClone covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    reference = _reference(voice_id)
    cloner = runtime.cloner

    # `_get_config` hardcodes one voice per language and is the only place the
    # choice is made, so it is overridden for the duration of the call rather
    # than reimplemented — every other thing it returns (model file, voice pack,
    # vocab, G2P, English fallback) is upstream's and should stay upstream's.
    # Bound to the instance rather than the class: `text` is captured in the
    # closure, so a class-level patch would be visible to any other cloner in
    # the process and would outlive this call if `generate` raised.
    original = cloner._get_config

    def _with_voice(lang):
        model_file, voices_file, vocab, g2p, voice, en_callable = original(lang)
        voice = _voice_for(runtime, lang, text, voices_file)
        return model_file, voices_file, vocab, g2p, voice, en_callable

    cloner._get_config = _with_voice
    try:
        with torch.inference_mode():
            cloner.generate(text=text, lang=code, reference_audio=reference,
                            output_path=out_wav)
    finally:
        del cloner._get_config

    # `generate` returns None and reports success by printing, so the file is
    # the only evidence there is that anything happened.
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
        raise RuntimeError("KokoClone wrote no audio")
    info = sf.info(out_wav)
    if info.frames == 0:
        raise RuntimeError("KokoClone produced an empty waveform")
    return int(info.samplerate)
