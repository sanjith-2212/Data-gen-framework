"""SILMA TTS v1 — an F5-TTS derivative shipped as a pip package, not as weights.

The Hub repo is a `model.pt`, a `vocab.txt`, a `config.yaml` and a copy of
F5-TTS's `finetune_cli.py`: no `config.json`, no `model_type`, nothing an
`Auto*` class can bind to. The code lives in `silma-tts` on PyPI and the loading
is done for you — `SilmaTTS()` hard-codes `hf://silma-ai/silma-tts/model.pt`
through `cached_path`, so the recipe's job is to point that cache somewhere the
disk guard can see and then get the two per-call decisions right.

150M parameters, Arabic and English, and the model card's headline feature is
full Tashkeel support: the package diacritises undiacritised Arabic with a CATT
encoder before synthesis, because Arabic orthography omits the short vowels and
an undiacritised prompt makes the model guess them.

THE ENGLISH IS SPED UP 1.3x BY AN UPSTREAM TYPO, and this recipe is where that
stops. `infer_process` decides whether to diacritise with

    arabic_char_pattern = re.compile(r'[\\u0600-\\u06FF ]')

— note the space inside the character class. `text_is_arabic("Hello there")` is
therefore True for any English sentence containing a space, which is all of
them. The diacritisation `re.sub` that follows matches only real Arabic ranges
and quietly does nothing, so the bug is invisible in the output text; but the
same branch sets `speed_inc_factor = 1.3`, and thirty lines later `speed = speed
* speed_inc_factor`. Every English clip would come out a third faster than
asked, at a duration the planner did not budget and a delivery no listener would
call natural — and it would never fail a check, because fast speech is still
speech. `force_tashkeel` is therefore passed per call, off for English, rather
than left at its default. Arabic keeps it, which is the whole point of the
model.

NO WHISPER, EVER. `preprocess_ref_audio_text` transcribes the reference with an
ASR pipeline in two cases: no `ref_text`, or a reference it decided to cut. The
first is handled by `needs_ref_text` and the `.txt` sidecar. The second is more
insidious — supplying the transcript is not enough, because a clip over 8.05 s
is trimmed and then *re-transcribed anyway*, on the reasonable grounds that the
caller's transcript no longer matches the audio. Rather than let a long
reference silently pull a second multi-gigabyte model into every worker, the
threshold is raised to cover this corpus's longest clip and `transcribe` is
replaced by something that raises. If the assumption is ever wrong the run says
so instead of quietly paying for it.

TWO NORMALISERS AND A DIACRITISER LOAD AT CONSTRUCTION. `SilmaTTS()` builds NeMo
pynini grammars for both English and Arabic and instantiates the CATT model
before it touches the checkpoint; expect load to be dominated by that rather
than by the 2.6 GB `model.pt`. It is per process, so it is a fixed cost per
worker and not per clip.

`nfe_step=16`, `cfg_strength=2`, `sway_sampling_coef=-1`, `cross_fade=0` are
left at their defaults deliberately: unlike its LEMAS-TTS cousin, SILMA's
published example calls `infer()` with nothing but `speed=1`, so the signature
defaults *are* the documented configuration.
"""
# `silma-tts` last and `--no-deps`, because its metadata asks for `torchcodec`,
# `torchvision>=0.21` and `gradio` — none of which anything on the inference
# path imports, and the first of which is version-locked to a torch this host
# cannot use. The real imports are declared above it by hand; installing them
# first means the bare package lands on a complete environment. `numpy<=1.26.4`
# is the package's own pin and a real one: the NeMo/pynini stack behind the text
# normaliser predates NumPy 2.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "torchdiffeq",
    "x_transformers>=1.31.14",
    "ema_pytorch>=0.5.2",
    "vocos",
    "transformers",
    "safetensors",
    "huggingface_hub",
    "hydra-core>=1.3.0",
    "omegaconf",
    "cached_path",
    "librosa",
    "soundfile",
    "numpy<=1.26.4",
    "matplotlib",
    "pydub",
    "tqdm",
    "unidecode",
    "tomli",
    # The Arabic side of the model. `nemo_text_processing` is the number and
    # date normaliser and drags in `pynini`, which is a compiled OpenFst binding
    # — there is a cp310 manylinux wheel, which is most of why this recipe is on
    # 3.10.
    "nemo_text_processing==1.1.0",
    "catt_tashkeel==1.0.2",
    "silma-tts==1.0.5 --no-deps",
]

# `numpy<=1.26.4` alone rules out the shared venv, and the pynini/NeMo pin
# closure is not something to impose on 83 other models.
ISOLATED_ENV = True

# `pynini==2.1.6.post1` publishes manylinux wheels for cp310 and cp312 and
# nothing else; 3.10 is also what `silma-tts` declares as its floor.
PYTHON_VERSION = "3.10"

# Everything is imported from the installed package.
SOURCE_CLONES = []


import io
import os

_WEIGHTS_REPO = "silma-ai/silma-tts"

# Arabic and English, per the card. The model is bilingual and nothing else.
_SUPPORTED = {"ar", "en"}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# The probe sentence is English and every MLAAD tier has transcribed English.
_PROBE_LANGUAGE = "en"

# Comfortably past this corpus's 11 s ceiling. Upstream's 8.05 s is a quality
# recommendation — "clone any voice with less than 8 seconds" — but the code
# enforces it by *cutting and re-transcribing*, which costs a whisper model. A
# slightly long prompt is the cheaper of the two mistakes, and in practice the
# reference tiers are 3-8 s so neither happens.
_MAX_REF_SEC = 12.0

_patched = False


class _Runtime:
    def __init__(self, tts):
        self.tts = tts
        self.rate = int(tts.target_sample_rate)


def _patch_no_asr() -> None:
    """Raise the reference-length threshold, and make `transcribe` fail loudly.

    Both edits exist to keep `whisper` out of the worker; see the docstring. The
    threshold is a default argument of `preprocess_ref_audio_text`, which
    `SilmaTTS.infer` calls positionally-by-name with no way to override, so the
    binding in `silma_tts.api` is wrapped rather than the parameter passed.
    """
    global _patched
    if _patched:
        return
    from silma_tts import api as silma_api
    from silma_tts.infer import utils_infer

    original = silma_api.preprocess_ref_audio_text

    def longer(ref_audio_orig, ref_text, show_info=print, max_allowed_ref_duration=None):
        return original(ref_audio_orig, ref_text, show_info, _MAX_REF_SEC)

    def no_asr(ref_audio, language=None):
        raise RuntimeError(
            "SILMA-TTS tried to transcribe its reference clip, which means "
            "either the .txt sidecar was empty or the clip was longer than "
            f"{_MAX_REF_SEC}s and got cut. Either way this would load "
            "whisper into every worker; the clip is rejected instead"
        )

    silma_api.preprocess_ref_audio_text = longer
    utils_infer.transcribe = no_asr
    silma_api.transcribe = no_asr
    _patched = True


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels.
    torch.backends.mkldnn.enabled = False

    # `SilmaTTS` fetches its own checkpoint through `cached_path`, whose default
    # cache is `~/.cache/cached_path` — outside HF_HOME, so the disk guard would
    # not see 2.6 GB arrive and the cleanup between models would not find it.
    # Handing it the HF hub directory puts the weights where everything else is.
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    cache_dir = os.path.join(hf_home, "hub")
    os.makedirs(cache_dir, exist_ok=True)

    from silma_tts.api import SilmaTTS

    _patch_no_asr()

    repo = (hf_model_id or "").strip()
    if repo and repo != _WEIGHTS_REPO:
        # There is nowhere to put it: the checkpoint path is a literal inside
        # `SilmaTTS.__init__`, and the `ckpt_file` argument is accepted and then
        # overwritten two lines later. Better to say so than to load the wrong
        # weights under the right name.
        print(
            f"  [silma] {repo} was requested but SilmaTTS hard-codes "
            f"{_WEIGHTS_REPO}; loading that"
        )

    tts = SilmaTTS(
        device=str(device),
        hf_cache_dir=cache_dir,
        # Both default to True and both are wanted: the NeMo normalisers spell
        # out numbers and dates, and the CATT model supplies the Arabic short
        # vowels the script omits. Whether the diacritiser actually *runs* is a
        # per-call decision — see `synthesize`.
        enable_normalizer=True,
        force_tashkeel=True,
    )
    return _Runtime(tts)


def _reference(voice_id: str) -> tuple:
    """(clip, transcript). Both, or a clear failure."""
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "SILMA-TTS is zero-shot cloning only — there are no preset voices "
            f"in the checkpoint — and voice_id was {voice_id!r}, which is not "
            "a readable clip"
        )
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            transcript = handle.read().strip()
    except OSError:
        transcript = ""
    if not transcript:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(candidate)}; SILMA-TTS "
            "would transcribe the clip itself with whisper, which is why this "
            "row is needs_ref_text"
        )
    return candidate, transcript


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"SILMA-TTS covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("SILMA-TTS was handed empty text")

    reference, ref_text = _reference(voice_id)

    # The one line the upstream typo makes load-bearing. On Arabic this runs the
    # CATT diacritiser and accepts the 1.3x that goes with a fully-vowelled
    # prompt, which is upstream's own compensation for tashkeel making the text
    # longer than the speech. On English it turns off a branch that does nothing
    # except apply that same 1.3x to text it was never meant to see.
    force_tashkeel = code == "ar"

    chatter = io.StringIO()
    try:
        with torch.inference_mode():
            from contextlib import redirect_stdout

            with redirect_stdout(chatter):
                runtime.tts.infer(
                    ref_file=reference,
                    ref_text=ref_text,
                    gen_text=body,
                    show_info=lambda *a, **k: None,
                    file_wave=out_wav,
                    seed=None,
                    speed=1.0,
                    force_tashkeel=force_tashkeel,
                    # NeMo spells out digits and dates. A corpus drawn from news
                    # and Wikipedia is full of both, and the raw digits would
                    # otherwise reach the tokeniser as characters.
                    normalize_numbers=True,
                )
    except Exception:
        tail = chatter.getvalue().strip().splitlines()[-20:]
        if tail:
            print("  [silma] output before the failure:\n    " + "\n    ".join(tail))
        raise

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("SILMA-TTS wrote no usable audio")
    return runtime.rate
