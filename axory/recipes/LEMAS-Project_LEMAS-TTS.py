"""LEMAS-TTS — a research checkout, not a package, and not a `transformers` model.

The Hub repo holds weights and a README and nothing else: `config.json` is two
keys, there is no `model_type`, no code, no `AutoModel` mapping. Every automated
tier had nothing to bind to, and the row's 62.6 hours went with it. The model
itself is real and complete — a flow-matching DiT with a Vocos head, the F5-TTS
lineage — but it lives in a GitHub checkout that is imported as a source tree
and driven through a hand-written `TTS` class.

WHAT THIS RECIPE IS. `lemas_tts.api.TTS` plus the exact parameter set from the
project's own `scripts/tts_multilingual.sh`, which is the only place upstream
states the inference configuration: `multilingual_grl` at `nfe_step=64`,
`cfg_strength=5.0`, `sway_sampling_coef=3.0`, `ref_ratio=1.0`, `--use_ema`,
`--separate_langs`, phone frontend. The defaults in `TTS.infer` are *not* those
(`nfe_step=32`, `cfg_strength=2`, `sway_sampling_coef=5`, `ref_ratio=None`) and
are the F5-TTS values the file was forked from, so taking the signature at face
value would run 62 hours at a configuration the authors never published.

TWO CHECKPOINTS, ONE OF THEM WRONG HERE. `multilingual_prosody` (1.38 GB) needs
the prosody encoder, and `build_tts` in the upstream script hard-disables the
prosody encoder for any `*_grl` model. Mixing them loads a 43 MB encoder the
`grl` graph has no input for. Only `multilingual_grl` is downloaded, which also
halves the 2.9 GB repo — the `demos/`, `uvr5/` denoiser and the bundled
`espeak-ng-data` are all skipped, and on a 250 GB box that is worth doing
deliberately rather than letting `snapshot_download` take the lot.

THE LANGUAGE IS NEVER GUESSED. `TTS.infer` calls `frontend.text2phn(text)` with
no language, and `text2phn` then falls back to `langid.classify`, over a
candidate set that includes `ar`, `ja`, `ko` and `th` — three of which have a
tokenizer and one of which (`ar`) does not, so a mis-detection is either a wrong
phoneme set or a bare `KeyError`. On single five-second sentences langid
confuses es/pt/it routinely. The planner already knows the language, so
`text2phn` is wrapped for the duration of the call to fill in the code it was
never given. This is the single most consequential line in the file: without it
a tenth of the Portuguese would be phonemised as Spanish and nothing downstream
could tell.

THE REFERENCE TRANSCRIPT IS MANDATORY, and this is why the catalog row is
`needs_ref_text=True`. `preprocess_ref_audio_text` responds to an empty
`ref_text` by constructing a `whisper-large-v3-turbo` pipeline and transcribing
— a second multi-gigabyte model in every worker, to recover a transcript that
is already sitting in a `.txt` sidecar next to the clip. Languages whose
reference tiers carry no transcript are skipped for this row instead.

THE TEMPORARY FILE LEAK IS FIXED HERE. `preprocess_ref_audio_text` writes its
silence-trimmed reference to `NamedTemporaryFile(delete=False)` and never
removes it — upstream is a CLI that exits, so it never mattered. At this row's
volume it is roughly 45,000 orphaned wavs, tens of gigabytes, on a disk with no
room for them; and since the same handful of reference clips is reused across
thousands of texts, it is also the same conversion done thousands of times. A
small bounded cache in front of it removes both, and unlinks what it evicts.

Ten languages, matching the model card exactly. The code's `langs` map also
lists `th`, and the phone frontend builds a Thai tokenizer, but Thai is in
neither the card nor the training set — an available tokenizer is not a
supported language.
"""
# Deliberately not `requirements.txt`, which is a 182-line frozen environment:
# `--extra-index-url .../cu121`, `torch==2.3.1` (no `sm_120` kernels, so it
# cannot run on this host at all), plus gradio, fastapi, boto3 and
# google-cloud-storage for a demo app this never launches. What is listed here
# is what the modules on the inference path actually import, at the versions the
# upstream file pins only where the pin is real: `numpy<2` because langid and
# the 1.26-era stack behind it predate NumPy 2, and `omegaconf`/`hydra-core`
# because the model config is loaded through them.
#
# torch and torchaudio go in bare on purpose — `tts_env.repair_torch_for_host`
# replaces whatever PyPI hands a 3.10 venv with a build that has Blackwell
# kernels, and a pin here would only be something for it to override.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "torchdiffeq",
    "x-transformers>=1.31.14",
    "ema-pytorch",
    "einops",
    "vocos",
    "transformers",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "omegaconf==2.3.0",
    "hydra-core>=1.3.0",
    "librosa",
    "soundfile",
    "numpy<2",
    "scipy",
    "matplotlib",
    "pydub",
    "tqdm",
    "psutil",
    "regex",
    "cached_path",
    # Text frontend. `phonemizer` talks to espeak-ng through a shared library,
    # and `espeakng-loader` ships one so the venv does not depend on the host
    # having a compatible `libespeak-ng.so` — the repo bundles its own copy for
    # the same reason, and `text_norm/tokenizer.py` prefers the loader when it
    # imports cleanly.
    "phonemizer==3.3.0",
    "espeakng-loader",
    "langid",
    "uroman",
    "jieba",
    "zhconv",
    "pypinyin",
    "pypinyin-dict",
    "num2words",
    "unidecode",
    "inflect",
]

# The pinned world above is incompatible with the shared venv's transformers 5
# and NumPy 2, and `numpy<2` in particular cannot be walked back for one model.
ISOLATED_ENV = True

# The README's badge, and the version `numpy<2` plus langid 1.1.6 are
# comfortable on. Nothing here needs 3.11.
PYTHON_VERSION = "3.10"

# `lemas_tts` is imported from the GitHub checkout; nothing else may shadow it.
# `load` clones it if the harness has not.
SOURCE_CLONES = ["LEMAS-TTS"]


import io
import os
import re
import subprocess
import sys
from collections import OrderedDict

_REPO_URL = "https://github.com/LEMAS-Project/LEMAS-TTS.git"
_CLONE_NAME = "LEMAS-TTS"
_WEIGHTS_REPO = "LEMAS-Project/LEMAS-TTS"

# Only the GRL checkpoint, its vocab and the Vocos head: 1.4 GB of a 2.9 GB
# repo. See the docstring for what is left behind and why.
_MODEL_NAME = "multilingual_grl"
_ALLOW_PATTERNS = [
    f"pretrained_models/ckpts/{_MODEL_NAME}/*",
    f"pretrained_models/data/{_MODEL_NAME}/*",
    "pretrained_models/ckpts/vocos-mel-24khz/*",
]

# `scripts/tts_multilingual.sh`, verbatim. Not the defaults in `TTS.infer`.
_INFER_KWARGS = {
    "nfe_step": 64,
    "cfg_strength": 5.0,
    "sway_sampling_coef": 3.0,
    "ref_ratio": 1.0,
    "speed": 1.0,
    "separate_langs": True,
    "no_ref_audio": False,
    "use_acc_grl": False,
    # The `grl` graph has no prosody encoder; `build_tts` disables it upstream
    # for exactly this model name, and `infer` defaults it to True.
    "use_prosody_encoder": False,
}

# The model card's ten. `api.TTS.langs` also carries `th`, and the phone
# frontend builds a Thai espeak tokenizer, but Thai is in neither the card nor
# the 150K-hour training set.
_SUPPORTED = {"zh", "en", "es", "ru", "fr", "de", "it", "pt", "id", "vi"}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# The probe sentence is English and every MLAAD tier has transcribed English.
_PROBE_LANGUAGE = "en"

_CJK = re.compile(r"[一-龥]")

# Reference clips are reused across thousands of texts; a handful is the whole
# working set. Bounded anyway, because nothing guarantees that.
_REF_CACHE_SIZE = 16
_ref_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
_preprocess_patched = False


class _Runtime:
    def __init__(self, tts):
        self.tts = tts
        self.rate = int(tts.target_sample_rate)


def _source_root() -> str:
    """The LEMAS-TTS checkout, cloned if `source_clone_dirs` did not supply one.

    The harness puts declared `SOURCE_CLONES` on `sys.path` before the worker
    starts, so the common case is a lookup. The clone is only for a machine
    where `.cache/git_src` has been cleared: this recipe is useless without the
    source tree and re-cloning 40 MB is better than failing 62 hours of work
    with "No module named lemas_tts".
    """
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, "lemas_tts", "api.py")):
            return entry

    # Prefer `git_src`, so the checkout lands where the harness will find it
    # next time; fall back to the HF cache, which is the one directory every
    # worker agrees on and the disk guard already watches.
    base = None
    for entry in sys.path:
        marker = os.sep + "git_src" + os.sep
        if entry and marker in entry + os.sep:
            base = entry[: entry.index(marker) + len(marker) - 1]
            break
    if base is None:
        hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
        base = os.path.join(hf_home, "axory_src")
    os.makedirs(base, exist_ok=True)
    dest = os.path.join(base, _CLONE_NAME)

    if not os.path.isfile(os.path.join(dest, "lemas_tts", "api.py")):
        print(f"  [lemas] no checkout on the path; cloning {_REPO_URL} into {dest}")
        subprocess.check_call(
            ["git", "clone", "--depth", "1", _REPO_URL, dest],
            stdout=sys.stderr.fileno(), stderr=sys.stderr.fileno(),
        )
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return dest


def _patch_preprocess() -> None:
    """Cache `preprocess_ref_audio_text`, and stop it leaking a wav per call.

    Upstream writes the trimmed reference to a `delete=False` temporary file and
    returns the path; nothing ever unlinks it, which is invisible in a CLI that
    exits and is tens of gigabytes here. The cache keys on (clip, transcript),
    which is what the function is a pure function of, unlinks what it evicts,
    and is patched onto `lemas_tts.api`'s binding rather than the defining
    module so it applies to the call `TTS.infer` actually makes.
    """
    global _preprocess_patched
    if _preprocess_patched:
        return
    from lemas_tts import api as lemas_api

    original = lemas_api.preprocess_ref_audio_text

    def cached(ref_audio_orig, ref_text, clip_short=True, show_info=print):
        key = (os.path.realpath(str(ref_audio_orig)), (ref_text or "").strip(), bool(clip_short))
        hit = _ref_cache.get(key)
        if hit is not None and os.path.isfile(hit[0]):
            _ref_cache.move_to_end(key)
            return hit
        result = original(ref_audio_orig, ref_text, clip_short, show_info)
        _ref_cache[key] = result
        while len(_ref_cache) > _REF_CACHE_SIZE:
            _, evicted = _ref_cache.popitem(last=False)
            try:
                os.unlink(evicted[0])
            except OSError:
                pass
        return result

    lemas_api.preprocess_ref_audio_text = cached
    _preprocess_patched = True


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import snapshot_download

    # This host SIGFPEs on CPU convolutions at >=128 channels; the mel frontend
    # and the reference encoder both qualify if anything lands on CPU.
    torch.backends.mkldnn.enabled = False

    _source_root()

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO
    snapshot = snapshot_download(
        repo,
        allow_patterns=_ALLOW_PATTERNS,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )
    pretrained = os.path.join(snapshot, "pretrained_models")

    # `api.py` computes `PRETRAINED_ROOT` and `CKPTS_ROOT` at import time, and
    # its search is "walk up from the source file looking for a
    # `pretrained_models` directory" — which, in a checkout that has none, ends
    # at `Path.cwd()` and then at the checkout root regardless. The env var is
    # the one supported override and has to be set before the import; the
    # explicit paths below make the whole question moot for everything except
    # the default argument of `vocoder_local_path`, which is also passed
    # explicitly. Belt and braces, because getting this wrong downloads a
    # second vocoder from `charactr/` and silently succeeds.
    os.environ["LEMAS_PRETRAINED_ROOT"] = pretrained

    ckpt = os.path.join(pretrained, "ckpts", _MODEL_NAME, f"{_MODEL_NAME}.safetensors")
    vocab = os.path.join(pretrained, "data", _MODEL_NAME, "vocab.txt")
    vocoder = os.path.join(pretrained, "ckpts", "vocos-mel-24khz")
    for path in (ckpt, vocab, vocoder):
        if not os.path.exists(path):
            raise RuntimeError(f"LEMAS-TTS snapshot is missing {path}")

    from lemas_tts.api import TTS

    _patch_preprocess()

    tts = TTS(
        model=_MODEL_NAME,
        ckpt_file=ckpt,
        vocab_file=vocab,
        vocoder_local_path=vocoder,
        device=str(device),
        # The checkpoint carries EMA weights and the upstream script asks for
        # them; without this the raw training weights are used instead.
        use_ema=True,
        frontend="phone",
        use_prosody_encoder=False,
    )
    return _Runtime(tts)


def _reference(voice_id: str) -> tuple:
    """(clip, transcript). Both, or a clear failure — see the docstring."""
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "LEMAS-TTS is zero-shot only — there are no preset voices in the "
            f"checkpoint — and voice_id was {voice_id!r}, which is not a "
            "readable clip"
        )
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            transcript = handle.read().strip()
    except OSError:
        transcript = ""
    if not transcript:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(candidate)}; without one "
            "LEMAS-TTS builds a whisper-large-v3-turbo pipeline per worker to "
            "recover it, which is why this row is needs_ref_text"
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
            f"LEMAS-TTS covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("LEMAS-TTS was handed empty text")
    if code == "zh" and not _CJK.search(body):
        # `text2phn` routes Chinese by detecting Han characters, not by the
        # language code, and the espeak tokenizer table has no `zh` entry — so
        # romanised Chinese takes the else-branch and dies on a KeyError three
        # frames in. Better to reject the text with the reason.
        raise RuntimeError("Chinese text with no Han characters has no phoneme path here")

    reference, ref_text = _reference(voice_id)
    tts = runtime.tts

    # `TTS.infer` phonemises with whatever `langid` guesses. Fill in the code
    # the planner already knows, for both the reference transcript and the
    # target text — they are the same language, because the reference is chosen
    # per language. Instance-level so a second runtime in this process is
    # unaffected, and restored unconditionally.
    frontend = tts.frontend
    original_text2phn = frontend.text2phn

    def forced(sentence, lang=None):
        return original_text2phn(sentence, lang=lang or code)

    frontend.text2phn = forced

    # `infer` narrates every clip to stdout — the preprocessing decisions, then
    # the full phoneme list twice. At this row's volume that buries the log. It
    # is captured rather than discarded so a failure still has its diagnostics.
    chatter = io.StringIO()
    try:
        with torch.inference_mode():
            from contextlib import redirect_stdout

            with redirect_stdout(chatter):
                tts.infer(
                    ref_file=reference,
                    ref_text=ref_text,
                    gen_text=body,
                    show_info=lambda *a, **k: None,
                    file_wave=out_wav,
                    seed=None,
                    **_INFER_KWARGS,
                )
    except Exception:
        tail = chatter.getvalue().strip().splitlines()[-20:]
        if tail:
            print("  [lemas] output before the failure:\n    " + "\n    ".join(tail))
        raise
    finally:
        frontend.text2phn = original_text2phn

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("LEMAS-TTS wrote no usable audio")
    return runtime.rate
