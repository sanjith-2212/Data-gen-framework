"""MeloTTS — hand-written recipe. 50.3 hours across six languages.

Every automated attempt died at `ModuleNotFoundError: No module named 'torch'`,
which is not a MeloTTS problem at all: the generated recipe assumed an isolated
env inherits the shared venv's torch, and it does not — `uv venv --python 3.12`
resolves `/usr/bin/python3.12`, so the inherited site-packages is Debian's. The
same trap caught Zonos. torch is named in `PIP_PACKAGES` here for that reason,
and left unpinned so `tts_env.repair_torch_for_host` can swap in a build with
sm_120 kernels.

The rest of the work is that `myshell-ai/MeloTTS-English` is one of *six* sibling
repos, one per language, and the class that loads them is `melo.api.TTS`, which
takes a locale string rather than a Hub id and fetches its own checkpoint and
config. So `load()` ignores the id it is handed — as the Piper recipe does, and
for the same reason — and builds a `TTS` per language on first use, caching it
on the runtime. Each one is a ~200 MB VITS plus a BERT prosody encoder, so a
worker asked for all six holds about 3 GB.

VOICE DIVERSITY. MeloTTS is a preset-voice model, so the framework hands it
`voice_id="default"` for every clip and any variety has to come from here. Each
checkpoint carries a `spk2id` map — English has five accents (US, British,
Indian, Australian, Default), the others one each — and the speaker is chosen by
hashing the clip text, so the choice survives a resume unchanged rather than
drifting when a crashed model restarts.

LANGUAGES THIS MODEL CANNOT DO. `LANG_TO_HF_REPO_ID` has English, Spanish,
French, Japanese, Chinese and Korean, and nothing else; the plan's list for
MeloTTS was topped up past that and also contains Gujarati, Kannada, Malayalam
and Burmese. Those four raise here by name, which the runner records as a
per-language skip.

WHY THE PINS AND THE ISOLATION. `requirements.txt` asks for
`transformers==4.27.4`, `librosa==0.9.1` and a dozen other exact versions. The
transformers pin cannot be honoured on this host — 4.27 predates the torch here
by four years — but it also does not need to be: the only transformers API
MeloTTS touches is `AutoTokenizer` and `AutoModelForMaskedLM` on plain BERT
checkpoints, which has not changed. 4.51.3 is the version already proven in the
CosyVoice env. `librosa` is left unpinned for the same reason; 0.9.1 needs a
numba that has no wheel for 3.12. Neither pin can live in the shared venv, hence
`ISOLATED_ENV`.

`numba` is not optional and is not in `requirements.txt`: `melo.monotonic_align`
imports `maximum_path_jit` from a numba-jitted `core.py`, and the alignment
search is on the inference path.

The `melo` package itself is not installed — `pip install melotts` publishes an
unrelated project — it is imported from the source clone under
`.cache/git_src/MeloTTS`, which `source_clone_dirs()` puts on the worker's path.
`PIP_PACKAGES` therefore lists what that clone needs to import, minus gradio and
tensorboard.

THE NLTK CORPORA ARE A RUNTIME DOWNLOAD, NOT A WHEEL. English g2p goes through
`g2p_en`, whose `__call__` runs `nltk.pos_tag`, and nothing in pip ships the
tagger data. A fresh venv therefore loads fine and then dies on the first clip
with `LookupError: Resource 'averaged_perceptron_tagger_eng' not found` — which
is how resolve pass 3 lost this row, at the probe rather than at load. So
`_ensure_nltk` fetches the four corpora up front, before the eager English model
is built, and the failure moves to load time where the pool can act on it.

They go to `~/.cache/axory/nltk_data` rather than the venv's own `nltk_data`
directory, for the same reason the OuteTTS recipe puts its speaker cache there:
the disk guard evicts virtualenvs under pressure, and re-downloading corpora on
every rebuild is pointless network. `averaged_perceptron_tagger` is fetched
alongside the `_eng` one because which name is looked up depends on the NLTK
version resolved into the env, and the pair costs 6 MB.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "numba",
    "soundfile",
    "librosa",
    "huggingface-hub",
    "cached_path",
    "txtsplit",
    "tqdm",
    "loguru",
    "langid",
    "num2words",
    "inflect",
    "unidecode",
    "anyascii",
    "pydub",
    # English g2p.
    "g2p_en",
    "eng_to_ipa",
    "nltk",
    # Chinese.
    "pypinyin",
    "cn2an",
    "jieba",
    # Japanese: `text/japanese.py` imports MeCab at module scope and says so.
    "mecab-python3",
    "unidic-lite",
    "fugashi",
    "pykakasi",
    # Korean. `g2pkk` does not declare `python-mecab-ko`, it probes for it at
    # call time, prints "you have to install python-mecab-ko" to stdout, and
    # then hands `annotate()` a None it immediately dereferences — so a missing
    # Korean tokeniser surfaces as `'NoneType' object has no attribute 'pos'`
    # from inside g2pkk rather than as an ImportError at load.
    "g2pkk",
    "python-mecab-ko",
    "jamo",
    # French and Spanish both phonemize through `gruut`.
    "gruut[de,es,fr]",
    # See "WHY THE PINS" above.
    "transformers==4.51.3",
]

ISOLATED_ENV = True

import fcntl
import hashlib
import os
import threading

# What `g2p_en` looks up, plus the sentence tokeniser MeloTTS's English cleaner
# reaches for. `punkt_tab` is the post-3.8.2 name for `punkt`; both are listed
# because the resolved NLTK version decides which one is asked for.
_NLTK_CORPORA = (
    "averaged_perceptron_tagger_eng",
    "averaged_perceptron_tagger",
    "cmudict",
    "punkt_tab",
    "punkt",
)

_NLTK_DIR = os.path.join(os.path.expanduser("~"), ".cache", "axory", "nltk_data")

# Only ever paid when a corpus is genuinely absent; see `_nltk_missing`. NLTK's
# downloader builds its opener with no timeout, so without this a blackholed
# address costs the kernel's full SYN retry budget instead of twenty seconds.
_NLTK_TIMEOUT = 20.0

# ISO 639-1 -> the locale string `melo.api.TTS` expects. `JP`/`KR` rather than
# `JA`/`KO`: MeloTTS uses its own codes and asserts on anything else.
_LOCALES = {
    "en": "EN",
    "es": "ES",
    "fr": "FR",
    "ja": "JP",
    "zh": "ZH",
    "ko": "KR",
}

# Asked for by the plan, absent from `LANG_TO_HF_REPO_ID`. Data, so the
# catalog's `languages=` tuple can be corrected against it.
_MISSING_LANGUAGES = ("gu", "kn", "ml", "my")

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, device):
        self.device = device
        self.models: dict = {}
        self.lock = threading.Lock()


def _nltk_missing(nltk, corpora) -> list:
    """Which of `corpora` NLTK cannot already resolve on disk.

    Asked so that the common case touches neither the lock nor the network.
    `nltk.download` treats an already-unpacked corpus as a no-op, but only
    after fetching its index from `raw.githubusercontent.com` — which is four
    anycast addresses here, one of which silently drops SYNs. A worker that
    drew the bad one sat in `connect()` for the full kernel retry budget:
    measured at 138-141 s against ~5 s for the workers that drew a good
    address, with every other instance queued behind the download lock for the
    duration. Nothing was ever fetched; all five corpora were already present.

    A corpus lands under one of three category directories depending on what it
    is, and NLTK offers no way to ask "by any category", so all three are tried.
    """
    missing = []
    for corpus in corpora:
        for path in (f"taggers/{corpus}", f"corpora/{corpus}",
                     f"tokenizers/{corpus}"):
            try:
                nltk.data.find(path)
                break
            except LookupError:
                continue
        else:
            missing.append(corpus)
    return missing


def _ensure_nltk() -> None:
    """Fetch the tagger corpora `g2p_en` needs. See the docstring.

    Held under a file lock because several MeloTTS instances start at once and
    `nltk.download` unzips into a shared directory: two writers racing on the
    same corpus leave a half-extracted tree that reads as corrupt for the rest
    of the run. The lock is only taken when there is something to fetch, so the
    steady state — every corpus already unpacked — costs five `find` calls.
    """
    import socket

    import nltk

    os.makedirs(_NLTK_DIR, exist_ok=True)
    if _NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, _NLTK_DIR)

    if not _nltk_missing(nltk, _NLTK_CORPORA):
        return

    lock_path = os.path.join(_NLTK_DIR, ".download.lock")
    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        previous = socket.getdefaulttimeout()
        socket.setdefaulttimeout(_NLTK_TIMEOUT)
        try:
            # Re-checked under the lock: the instance that held it may have
            # been fetching the very corpus this one queued up for.
            for corpus in _nltk_missing(nltk, _NLTK_CORPORA):
                # Not fatal on its own. A genuinely missing tagger surfaces at
                # the first clip with NLTK's own LookupError, which names the
                # resource.
                try:
                    nltk.download(corpus, download_dir=_NLTK_DIR, quiet=True,
                                  raise_on_error=True)
                except Exception:
                    continue
        finally:
            socket.setdefaulttimeout(previous)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _model(runtime, locale: str):
    with runtime.lock:
        cached = runtime.models.get(locale)
        if cached is not None:
            return cached

        from melo.api import TTS

        model = TTS(language=locale, device=runtime.device)
        # `spk2id` is an ordered mapping of accent name -> speaker index. Sorted
        # so the hash below lands on the same accent whatever order the config
        # happened to serialise in.
        speakers = sorted(int(v) for v in model.hps.data.spk2id.values())
        runtime.models[locale] = (model, speakers or [0])
        return runtime.models[locale]


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    del hf_model_id  # the locale decides the checkpoint, not the id we are given

    _ensure_nltk()
    runtime = _Runtime("cuda" if str(device).startswith("cuda") else "cpu")
    # English eagerly, so a broken install fails at load — where the pool can
    # retire the instance — rather than in the middle of a batch.
    _model(runtime, "EN")
    return runtime


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    # No cloning: MeloTTS has preset accents only, and a reference path would be
    # meaningless to it.
    del voice_id

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    locale = _LOCALES.get(code)
    if locale is None:
        raise RuntimeError(
            f"MeloTTS has no checkpoint for language {code!r}"
            + (" (known gap)" if code in _MISSING_LANGUAGES else "")
        )

    model, speakers = _model(runtime, locale)
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    speaker_id = speakers[digest % len(speakers)]

    # `quiet=True` suppresses a per-clip tqdm bar and a dump of the sentence
    # split to stdout; at several clips a second that is the dominant entry in
    # the worker log.
    model.tts_to_file(text, speaker_id, out_wav, quiet=True)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
        raise RuntimeError(f"MeloTTS wrote no audio for locale {locale}")
    return int(model.hps.data.sampling_rate)
