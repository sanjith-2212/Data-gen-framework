"""TinyTTS — hand-written recipe. 13.3 hours of English.

`backtracking/tiny-tts` ships four files and no README, no inference code and no
symbol table: `G.pth` (17 MB), `tinytts.onnx` (6.5 MB), `tinytts_fp16.onnx`
(3.5 MB) and a `config.json`. The config is a Bert-VITS2 training config and it
lies about the model in two places, so it cannot be used to drive inference on
its own. The architecture had to be recovered from the weights.

WHAT THE WEIGHTS SAY. `G.pth` carries `enc_p.emb.weight (219, 32)`,
`enc_p.tone_emb.weight (16, 32)` and `enc_p.language_emb.weight (10, 32)`. 219
symbols and 16 tones is not Bert-VITS2 — the clone in `.cache/git_src` reports
112 symbols and 12 tones — it is an exact match for MeloTTS, whose
`melo/text/symbols.py` builds 219 symbols and 16 tones out of its seven language
inventories. The `num_tones: 6` and `num_languages: 1` in `config.json` are
leftovers from whatever config the trainer started from and disagree with the
tensors that actually exist; the tensors win.

So TinyTTS is a MeloTTS-architecture VITS distilled down to `inter_channels` and
`hidden_channels` of 32 — hence the name, hence 6.5 MB — trained on one English
male speaker (`spk2id: {"MALE": 0}`) at 44.1 kHz. Which means the front end is
MeloTTS's English front end verbatim, and this recipe drives the ONNX graph with
it rather than reimplementing g2p.

WHY ONNX AND NOT `G.pth`. Loading the checkpoint would mean instantiating
MeloTTS's `SynthesizerTrn` with a hand-built hyperparameter object, and the
config that would have to supply it is the one that is wrong. `tinytts.onnx`
exports the whole thing — text encoder, stochastic duration predictor, flow and
HiFiGAN — behind the eleven inputs of `melo.models.SynthesizerTrn.infer`, with
`text_length` and `audio_length` dynamic, so there is nothing left to guess.
`sdp_ratio` is not an input: it was frozen at export.

THIS IS A CPU ROW, LIKE MATCHA. onnxruntime on the CPU synthesises at RTF x49 on
one thread and x73 on two; past two threads it stops scaling (x56 at four, x68
at eight), which is what a 32-channel network on a 56-core box should do. There
is no GPU build in `PIP_PACKAGES` and no reason for one — 13.3 hours of audio is
about eleven minutes of single-stream compute. Schedule it by worker count, not
by GPU slot, and give each worker two threads.

The env is torch-free. Nothing on the path here needs it: onnxruntime for the
model, `g2p_en` for out-of-dictionary words (pure numpy), and `transformers` for
the `bert-base-uncased` *tokenizer* only, which is what MeloTTS's `g2p` uses to
group phonemes into words. `tts_env_worker` guards its `import torch` with
try/except, so a venv without it works; this one is about 400 MB against the
several gigabytes a torch env costs, and it is the reason many instances of this
model can be held resident at once.

BERT IS OFF. `config.json` sets `disable_bert: true`, and MeloTTS's own
`get_text_for_tts_infer` honours that by feeding zeros of shape `(1024, T)` and
`(768, T)`. The graph still takes both tensors because the exporter traced the
full signature; `enc_p.bert_proj` and `enc_p.ja_bert_proj` exist in the
checkpoint and simply see zeros. Do not "fix" this by wiring up a real BERT — the
model was trained with the projections dead and a live one detunes it.

THE JAPANESE STUB. `melo/text/english.py` ends its imports with
`from .japanese import distribute_phone`, and `melo/text/japanese.py` imports
MeCab and builds a `tohoku-nlp/bert-base-japanese-v3` tokenizer at module scope.
`distribute_phone` is six lines of pure Python that allocate phonemes across
sub-word pieces. Rather than install mecab-python3, unidic-lite and fugashi and
pull a Japanese BERT tokenizer over the network for an English-only model, this
recipe puts a stub module in `sys.modules` first. That is the whole hack, and it
is why the dependency list is short.

`melo` itself is imported from the `MeloTTS` source clone that
`source_clone_dirs()` puts on the worker path — `pip install melotts` publishes
an unrelated project — which is the same arrangement the MeloTTS recipe uses.
`melo/text/cmudict_cache.pickle` is already in that checkout, so `get_dict()`
loads it instead of racing several workers to rebuild it.

THE NLTK CORPORA ARE A RUNTIME DOWNLOAD. `g2p_en.__call__` runs `nltk.pos_tag`
and no wheel ships the tagger. A fresh venv loads fine and then dies on the first
out-of-dictionary word. `_ensure_nltk` fetches them up front, under a file lock,
into `~/.cache/axory/nltk_data` — shared with the MeloTTS recipe, and outside the
virtualenv so the disk guard's evictions do not cost a re-download.

VOICE DIVERSITY. One speaker, no cloning, no presets. What variety there is comes
from two places. The duration predictor's noise is an unseeded `RandomNormal`
inside the exported graph, so two runs of the same sentence differ — verified —
and the prosody is not stamped out identically across the run. On top of that
`speed` is picked from three values by hashing the clip text, which spreads the
speaking rate a little and, being a hash, survives a resume unchanged rather than
drifting when a crashed worker restarts.

Measured: 3.61 s of speech for the nine words of "the quick brown fox...", i.e.
150 wpm, which is exactly the rate the plan's `words = hours * 9000` assumes.
79-86 % voiced frames, median f0 153-158 Hz, spectral flatness 0.05 — a male
voice, and real speech rather than the noise a mismatched symbol table produces.
"""
PIP_PACKAGES = [
    "onnxruntime",
    "numpy",
    "scipy",
    "soundfile",
    "huggingface-hub",
    "txtsplit",
    # MeloTTS's English front end.
    "g2p_en",
    "nltk",
    "inflect",
    "unidecode",
    "anyascii",
    "num2words",
    "eng_to_ipa",
    # Tokenizer only — see the docstring. Pinned to the version already proven
    # in the MeloTTS env.
    "transformers==4.51.3",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES = ["MeloTTS"]

import fcntl
import hashlib
import os
import re
import sys
import threading
import types

_DEFAULT_REPO = "backtracking/tiny-tts"

# The fp32 export. `tinytts_fp16.onnx` halves the file but onnxruntime's CPU
# provider casts fp16 back to fp32 for every op, so it is slower here and buys
# 3 MB of disk that nothing is short of.
_ONNX = "tinytts.onnx"

# From `config.json`: `sampling_rate: 44100`, `add_blank: true`, `n_speakers: 1`,
# `spk2id: {"MALE": 0}`, `disable_bert: true`. These four the config gets right.
_SAMPLE_RATE = 44100
_SPEAKER_ID = 0
_BERT_DIM = 1024
_JA_BERT_DIM = 768

# MeloTTS inference defaults (`melo/api.py::tts_to_file`).
_NOISE_SCALE = 0.6
_NOISE_SCALE_W = 0.8

# See "VOICE DIVERSITY". Narrow on purpose: 150 wpm is already the target rate,
# so this is jitter, not a correction.
_SPEEDS = (0.95, 1.0, 1.05)

# `melo/api.py::audio_numpy_concat` pads 50 ms between sentence pieces.
_JOIN_PAUSE = 0.05

# `txtsplit(text, 256, 512)`, as `melo/split_utils.py::split_sentences_latin`
# calls it: aim for 256 characters a piece, hard-split at 512.
_SPLIT_TARGET = 256
_SPLIT_MAX = 512

_THREADS = int(os.environ.get("AXORY_TINYTTS_THREADS", "2") or 2)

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

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

_IMPORT_LOCK = threading.Lock()
_FRONTEND = None


class _Runtime:
    def __init__(self, session, frontend):
        self.session = session
        self.frontend = frontend
        self.lock = threading.Lock()


class _Frontend:
    """MeloTTS's English g2p plus its symbol tables."""

    def __init__(self, english, symbols, language_id_map, language_tone_start_map):
        self.english = english
        self.symbol_to_id = {s: i for i, s in enumerate(symbols)}
        self.language_id = language_id_map["EN"]
        self.tone_start = language_tone_start_map["EN"]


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

    File-locked because several TinyTTS instances start at once and
    `nltk.download` unzips into a shared directory: two writers racing on one
    corpus leave a half-extracted tree that reads as corrupt for the rest of the
    run. The lock is only taken when there is something to fetch, so the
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
                # the first out-of-dictionary word with NLTK's own LookupError,
                # which names the resource.
                try:
                    nltk.download(corpus, download_dir=_NLTK_DIR, quiet=True,
                                  raise_on_error=True)
                except Exception:
                    continue
        finally:
            socket.setdefaulttimeout(previous)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _frontend() -> _Frontend:
    """Import MeloTTS's English front end, stubbing the Japanese module first.

    Module-level import side effects — `G2p()`, the cmudict pickle and the
    `bert-base-uncased` tokenizer — happen once per process, under a lock,
    because `synthesize` can be called from several threads.
    """
    global _FRONTEND
    with _IMPORT_LOCK:
        if _FRONTEND is not None:
            return _FRONTEND

        if "melo.text.japanese" not in sys.modules:
            # See "THE JAPANESE STUB". `melo.text` has to be imported first so
            # the stub can be attached as its attribute; that module is
            # `from .symbols import *` and pulls in nothing.
            import melo.text  # noqa: F401

            stub = types.ModuleType("melo.text.japanese")

            def distribute_phone(n_phone, n_word):
                """Verbatim from `melo/text/japanese.py`."""
                phones_per_word = [0] * n_word
                for _ in range(n_phone):
                    phones_per_word[phones_per_word.index(min(phones_per_word))] += 1
                return phones_per_word

            stub.distribute_phone = distribute_phone
            sys.modules["melo.text.japanese"] = stub
            setattr(sys.modules["melo.text"], "japanese", stub)

        import melo.text.english as english
        from melo.text.symbols import (
            language_id_map,
            language_tone_start_map,
            symbols,
        )

        if len(symbols) != 219:
            raise RuntimeError(
                "the MeloTTS checkout on the path has "
                f"{len(symbols)} symbols; TinyTTS's embedding is 219 wide"
            )

        _FRONTEND = _Frontend(english, symbols, language_id_map,
                              language_tone_start_map)
        return _FRONTEND


def _intersperse(seq, item=0):
    """`melo/commons.py::intersperse`, for `add_blank: true`."""
    out = [item] * (len(seq) * 2 + 1)
    out[1::2] = seq
    return out


def _split(text: str):
    """`melo/split_utils.py::split_sentences_latin`.

    Reimplemented rather than imported: `split_utils` imports torchaudio at
    module scope and this env has no torch.
    """
    from txtsplit import txtsplit

    text = re.sub("[。！？；]", ".", text)
    text = re.sub("[，]", ",", text)
    text = re.sub("[“”]", '"', text)
    text = re.sub("[‘’]", "'", text)
    text = re.sub(r"[\<\>\(\)\[\]\"\«\»]+", "", text)
    pieces = [item.strip() for item in txtsplit(text, _SPLIT_TARGET, _SPLIT_MAX)
              if item.strip()]
    return pieces or [text.strip()]


def _encode(frontend: _Frontend, piece: str):
    """Text -> the `x` / `tone` / `language` triple the graph wants."""
    # `melo/api.py` splits runs of camelCase before the front end sees them.
    piece = re.sub(r"([a-z])([A-Z])", r"\1 \2", piece)
    norm = frontend.english.text_normalize(piece)
    phones, tones, _word2ph = frontend.english.g2p(norm)

    missing = [p for p in phones if p not in frontend.symbol_to_id]
    if missing:
        raise RuntimeError(f"g2p produced symbols TinyTTS has no id for: {missing!r}")

    ids = [frontend.symbol_to_id[p] for p in phones]
    tones = [t + frontend.tone_start for t in tones]
    languages = [frontend.language_id] * len(ids)
    return _intersperse(ids), _intersperse(tones), _intersperse(languages)


def load(hf_model_id: str, device: str):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    # CPU only; see the docstring. The device the pool hands us is ignored the
    # way the Matcha recipe ignores it.
    del device

    repo = (hf_model_id or _DEFAULT_REPO).strip() or _DEFAULT_REPO
    _ensure_nltk()
    frontend = _frontend()

    onnx_path = hf_hub_download(repo_id=repo, filename=_ONNX)

    options = ort.SessionOptions()
    options.intra_op_num_threads = _THREADS
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, options,
                                   providers=["CPUExecutionProvider"])

    names = {i.name for i in session.get_inputs()}
    expected = {"x", "x_lengths", "sid", "tone", "language", "bert", "ja_bert",
                "noise_scale", "noise_scale_w", "length_scale"}
    if not expected.issubset(names):
        raise RuntimeError(f"{repo}/{_ONNX} has inputs {sorted(names)}; "
                           f"expected {sorted(expected)}")

    return _Runtime(session, frontend)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    # Single speaker, no cloning: a reference path would mean nothing here.
    del voice_id

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code != "en":
        raise RuntimeError(f"TinyTTS is English-only; asked for {code!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("TinyTTS was handed empty text")

    digest = int(hashlib.sha256(body.encode("utf-8")).hexdigest()[:16], 16)
    speed = _SPEEDS[digest % len(_SPEEDS)]

    gap = np.zeros(int(_SAMPLE_RATE * _JOIN_PAUSE / speed), dtype=np.float32)
    segments = []
    for piece in _split(body):
        ids, tones, languages = _encode(runtime.frontend, piece)
        count = len(ids)
        feed = {
            "x": np.asarray([ids], dtype=np.int64),
            "x_lengths": np.asarray([count], dtype=np.int64),
            "sid": np.asarray([_SPEAKER_ID], dtype=np.int64),
            "tone": np.asarray([tones], dtype=np.int64),
            "language": np.asarray([languages], dtype=np.int64),
            "bert": np.zeros((1, _BERT_DIM, count), dtype=np.float32),
            "ja_bert": np.zeros((1, _JA_BERT_DIM, count), dtype=np.float32),
            "noise_scale": np.asarray([_NOISE_SCALE], dtype=np.float32),
            "noise_scale_w": np.asarray([_NOISE_SCALE_W], dtype=np.float32),
            "length_scale": np.asarray([1.0 / speed], dtype=np.float32),
        }
        # The session is stateless but onnxruntime's own thread pool is not
        # reentrant across concurrent `run` calls at these thread counts.
        with runtime.lock:
            audio = runtime.session.run(None, feed)[0]
        segments.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        segments.append(gap)

    wave = np.concatenate(segments[:-1] if len(segments) > 1 else segments)
    if wave.size == 0 or not np.isfinite(wave).all():
        raise RuntimeError("TinyTTS produced empty or non-finite audio")

    sf.write(out_wav, wave, _SAMPLE_RATE)
    return _SAMPLE_RATE
