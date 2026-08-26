"""OpenVoice V2 — hand-written recipe. 52.7 hours across six languages.

Every automated attempt ended at `ModuleNotFoundError: No module named
'MeloTTS'`, which is the LLM guessing at a package name but is also, in
substance, the right diagnosis: OpenVoice V2 is not a text-to-speech model at
all. It is a *tone-colour converter*. The pipeline is two stages — MeloTTS speaks
the sentence in one of its preset accents, then OpenVoice's converter rewrites
the timbre of that audio to match a reference clip — and the repo
`myshell-ai/OpenVoiceV2` contains only the second half: a converter checkpoint
and eleven pre-computed base-speaker embeddings, one per MeloTTS accent. There
is no synthesiser in it.

So this recipe drives both packages, `melo` and `openvoice`, from their source
clones (`source_clone_dirs()` puts both roots on the worker's path), and
`PIP_PACKAGES` is the union of what they import. Most of it is MeloTTS's; see
`myshell-ai_MeloTTS-English.py` for why `transformers` is pinned to 4.51.3
rather than the `4.27.4` in `requirements.txt`, why `numba` is not optional, and
why `torch` has to be named at all in an isolated env.

THE SPEAKER-EMBEDDING PAIRING IS NOT COSMETIC. `convert()` takes both a source
and a target embedding, and the source has to be the embedding of the accent
that actually produced the audio. MeloTTS's `spk2id` keys (`EN-US`, `EN_INDIA`,
`ZH`, …) map to the repo's `base_speakers/ses/*.pth` by lowercasing and turning
underscores into hyphens. Handing `convert` the wrong source embedding does not
raise; it produces audio in a voice that is neither the base speaker's nor the
reference's.

WHY NOT `se_extractor.get_se`. The documented path runs the reference clip
through Whisper or a VAD, splits it into segments, writes them to a scratch
directory and averages their embeddings. That exists because OpenVoice's demo
takes arbitrary user uploads. Our references are already what that pipeline is
trying to produce — single-speaker MLAAD clips of five to eleven seconds — so
`extract_se([clip])` is called directly. It skips a `faster-whisper` download
per env, a scratch tree per clip, and a whole class of "No audio segments
found!" failures on short references.

THE WATERMARK IS OFF. `ToneColorConverter(enable_watermark=True)` — the default
— loads `wavmark` and embeds a recoverable payload in every clip. Chatterbox
does the same thing unconditionally and we live with it, but here it is a
keyword argument, and a dataset built to train fake-audio detectors should not
carry an artificial signal that a detector could learn instead of the thing we
want it to learn. It is also one fewer download and one fewer failure mode.

The keyword has to be passed to the constructor, not undone afterwards. It is
read at `api.py:105` and the very next line is a bare `import wavmark`, so
building the converter with the default and then setting `watermark_model = None`
— which is what this recipe did through resolve pass 5 — raises
`ModuleNotFoundError: No module named 'wavmark'` before the assignment is ever
reached. `wavmark` is deliberately not in `PIP_PACKAGES`; the point is not to
have it.

And passing it plainly does not work either, because the flag is broken upstream:
`ToneColorConverter.__init__(self, *args, **kwargs)` forwards **everything** to
`OpenVoiceBaseClass.__init__` before reading `kwargs.get('enable_watermark')`, and
the base has no such parameter, so the only supported way to turn the watermark
off is `TypeError: OpenVoiceBaseClass.__init__() got an unexpected keyword
argument 'enable_watermark'`. `_allow_watermark_kwarg` wraps the base initialiser
to drop the key. That leaves the subclass's own `kwargs.get` untouched — it reads
the dict it was handed, not the one the base saw — so the documented behaviour
happens for the first time. Patching the base rather than stubbing `wavmark` is
the smaller lie: a stub would still have us build a watermark model and throw it
away, and would hide a real regression if upstream ever started needing one.

LANGUAGES. The six MeloTTS locales and no others; the converter is
language-agnostic but it has nothing to convert without a base speaker. The
plan's list for OpenVoice V2 is exactly these six, so there is no gap here.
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
    "g2p_en",
    "eng_to_ipa",
    "nltk",
    "pypinyin",
    "cn2an",
    "jieba",
    "mecab-python3",
    "unidic-lite",
    "fugashi",
    "pykakasi",
    # `g2pkk` probes for `python-mecab-ko` at call time instead of declaring it,
    # and dereferences the None it falls back to — see the MeloTTS recipe.
    "g2pkk",
    "python-mecab-ko",
    "jamo",
    "gruut[de,es,fr]",
    "transformers==4.51.3",
]

ISOLATED_ENV = True

import hashlib
import os
import tempfile
import threading

_CONVERTER_REPO = "myshell-ai/OpenVoiceV2"
_CONVERTER_CONFIG = "converter/config.json"
_CONVERTER_CKPT = "converter/checkpoint.pth"
_SES_TEMPLATE = "base_speakers/ses/{name}.pth"

_LOCALES = {
    "en": "EN",
    "es": "ES",
    "fr": "FR",
    "ja": "JP",
    "zh": "ZH",
    "ko": "KR",
}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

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


class _Runtime:
    def __init__(self, converter, device, sample_rate):
        self.converter = converter
        self.device = device
        self.sample_rate = sample_rate
        self.bases: dict = {}       # melo locale -> (TTS, [(speaker_id, ses name)])
        self.source_ses: dict = {}  # ses name -> tensor
        self.target_ses: dict = {}  # reference clip path -> tensor
        self.lock = threading.Lock()


def _download(filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=_CONVERTER_REPO, filename=filename,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _ses_name(spk2id_key: str) -> str:
    """`EN_INDIA` -> `en-india`, the naming the repo's `ses/` directory uses."""
    return spk2id_key.strip().lower().replace("_", "-")


def _nltk_missing(nltk, corpora) -> list:
    """Which of `corpora` NLTK cannot already resolve on disk.

    Asked so that the common case touches neither the lock nor the network.
    `nltk.download` treats an already-unpacked corpus as a no-op, but only
    after fetching its index from `raw.githubusercontent.com` — which is four
    anycast addresses here, one of which silently drops SYNs. A worker that
    drew the bad one sat in `connect()` for the full kernel retry budget:
    measured at 138-141 s elsewhere in this pipeline against ~5 s for the
    workers that drew a good address. Nothing was ever fetched; the corpora
    were already present.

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
    """Fetch the corpora `g2p_en` needs; pip carries the code, not the data.

    The base speaker is MeloTTS, whose English cleaner phonemises through
    `g2p_en` -> `nltk.pos_tag`, and a fresh venv ships neither the tagger nor
    CMUdict. Both tagger names are tried because the `_eng` suffix arrived in
    NLTK 3.8.2 and which one is requested depends on the version resolved here.

    The shared cache directory rather than this venv's own, so that the copy
    MeloTTS and TinyTTS already unpacked counts and nothing is fetched twice —
    and the same file lock they use, because it only works if every writer
    into that directory takes it.
    """
    import fcntl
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
                try:
                    nltk.download(corpus, download_dir=_NLTK_DIR, quiet=True,
                                  raise_on_error=True)
                except Exception:
                    continue
        finally:
            socket.setdefaulttimeout(previous)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _allow_watermark_kwarg() -> None:
    """Let `enable_watermark=False` reach the subclass that reads it.

    See "THE WATERMARK IS OFF". Idempotent, because several instances load in
    the same worker and double-wrapping would be harmless but pointless.
    """
    from openvoice import api

    base = api.OpenVoiceBaseClass
    if getattr(base.__init__, "_axory_wrapped", False):
        return

    original = base.__init__

    def __init__(self, *args, **kwargs):
        kwargs.pop("enable_watermark", None)
        return original(self, *args, **kwargs)

    __init__._axory_wrapped = True
    base.__init__ = __init__


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    _ensure_nltk()

    # PyTorch 2.6 flipped `torch.load`'s `weights_only` default to True, and both
    # the converter checkpoint and the `ses/*.pth` embeddings are pre-2.6 pickles
    # that trip it. Restored for this process only, and only for files we have
    # just downloaded from the model's own Hub repo — the same trust level as the
    # safetensors every other recipe loads without comment.
    if getattr(torch.load, "__name__", "") != "_trusted_load":
        _original = torch.load

        def _trusted_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _original(*args, **kwargs)

        torch.load = _trusted_load

    del hf_model_id  # always the converter repo

    from openvoice.api import ToneColorConverter

    _allow_watermark_kwarg()

    target = "cuda:0" if str(device).startswith("cuda") else "cpu"
    # `OpenVoiceBaseClass.__init__` asserts on CUDA availability by substring, so
    # it needs a real device string rather than the bare "cuda" we may be handed.
    if str(device).startswith("cuda") and ":" in str(device):
        target = str(device)

    # See the docstring: no wavmark, no embedded payload, and the flag has to be
    # here because the import it guards happens inside `__init__`.
    converter = ToneColorConverter(
        _download(_CONVERTER_CONFIG), device=target, enable_watermark=False
    )
    converter.load_ckpt(_download(_CONVERTER_CKPT))
    if converter.watermark_model is not None:
        raise RuntimeError("OpenVoice built a watermark model despite enable_watermark=False")

    runtime = _Runtime(converter, target, int(converter.hps.data.sampling_rate))
    # English eagerly, so an install problem surfaces at load time.
    _base(runtime, "EN")
    return runtime


def _base(runtime, locale: str):
    with runtime.lock:
        cached = runtime.bases.get(locale)
        if cached is not None:
            return cached

        from melo.api import TTS

        model = TTS(language=locale, device=runtime.device)
        # Sorted by name so the hash in `synthesize` lands on the same accent
        # regardless of the order the config serialised `spk2id` in.
        speakers = [
            (int(index), _ses_name(key))
            for key, index in sorted(model.hps.data.spk2id.items())
        ]
        if not speakers:
            raise RuntimeError(f"MeloTTS locale {locale} exposed no speakers")
        runtime.bases[locale] = (model, speakers)
        return runtime.bases[locale]


def _source_embedding(runtime, ses_name: str):
    import torch

    with runtime.lock:
        cached = runtime.source_ses.get(ses_name)
        if cached is not None:
            return cached
        tensor = torch.load(
            _download(_SES_TEMPLATE.format(name=ses_name)), map_location=runtime.device
        )
        runtime.source_ses[ses_name] = tensor
        return tensor


def _target_embedding(runtime, clip_path: str):
    with runtime.lock:
        cached = runtime.target_ses.get(clip_path)
        if cached is not None:
            return cached
        # One forward pass of the reference encoder over the whole clip. Cached
        # because a worker reuses a handful of references across thousands of
        # requests and this is not free.
        tensor = runtime.converter.extract_se([clip_path])
        runtime.target_ses[clip_path] = tensor
        return tensor


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "OpenVoice V2 converts timbre onto a reference clip; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    locale = _LOCALES.get(code)
    if locale is None:
        raise RuntimeError(
            f"OpenVoice V2 has no MeloTTS base speaker for language {code!r}"
        )

    model, speakers = _base(runtime, locale)
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    speaker_id, ses_name = speakers[digest % len(speakers)]

    source = _source_embedding(runtime, ses_name)
    target = _target_embedding(runtime, candidate)

    # The base speaker's audio is an intermediate, not an artifact: written next
    # to the output so it lands on the same (already disk-guarded) volume, and
    # removed whether or not the conversion succeeds.
    handle, staged = tempfile.mkstemp(
        suffix=".wav", prefix="openvoice_base_", dir=os.path.dirname(out_wav) or None
    )
    os.close(handle)
    try:
        model.tts_to_file(text, speaker_id, staged, quiet=True)
        if not os.path.getsize(staged):
            raise RuntimeError(f"MeloTTS base speaker {locale} wrote no audio")
        runtime.converter.convert(
            audio_src_path=staged, src_se=source, tgt_se=target,
            output_path=out_wav, tau=0.3,
        )
    finally:
        try:
            os.unlink(staged)
        except OSError:
            pass

    if not os.path.isfile(out_wav) or not os.path.getsize(out_wav):
        raise RuntimeError("OpenVoice V2 conversion produced no audio")
    return runtime.sample_rate
