"""GPT-SoVITS v2 — hand-written recipe. 50.3 hours across four languages.

`lj1995/GPT-SoVITS` is a bag of loose checkpoints, not a loadable model: five
`.ckpt`/`.pth` files for six different model versions, a Chinese HuBERT, a
Chinese RoBERTa, and nothing a `transformers` Auto class could open. The code
that assembles them lives only in the GitHub repo, under `GPT_SoVITS/`, and it
is written to be run from the repo root by `webui.py`. Every automated attempt
foundered on that: the entry point is not importable from the checkout root
alone, and half of what it does depends on the process's working directory.

THREE PATH FACTS, ALL LOAD-BEARING.

1. `TTS_infer_pack/TTS.py` does `from process_ckpt import ...`, `from module...`,
   `from AR.models...`, `from sv import SV` — bare names that only resolve with
   `<clone>/GPT_SoVITS` on `sys.path`. It *also* does `from tools.i18n...`, and
   `module/models.py` reaches for `GPT_SoVITS.f5_tts.model.modules`, which only
   resolve with `<clone>` itself on the path. Both, or nothing imports.
   `source_clone_dirs()` supplies the second; this recipe adds the first — and
   in front of everything else, because being on the path is not the same as
   being ahead of the checkouts that own the same names. See `SOURCE_CLONES`
   and `_clone_root` for the two ways that bit us.

2. The working directory has to be the clone root for the whole life of the
   runtime, not just during `load()`. `sv.py` appends `f"{os.getcwd()}/GPT_SoVITS
   /eres2net"` at import; `TTS_Config` creates `GPT_SoVITS/configs/`; and the
   Chinese g2p downloads and then reads `GPT_SoVITS/text/G2PWModel` — that last
   one on the first Chinese clip, long after loading. So `synthesize()` chdirs
   too, under a lock, and `out_wav` is made absolute before it does.

3. Weights go *into the clone*, at the paths the defaults name, rather than into
   the Hub cache with the config pointed at them. `TTS_Config` silently replaces
   any path that does not exist with its own default and prints a note — so a
   wrong path does not raise, it loads a different model, or fails four frames
   later with a shape mismatch. Matching the expected layout removes the class.

WHY v2 AND NOT v3/v4/v2Pro. v3 and v4 append a diffusion + BigVGAN vocoder stage
for a modest quality gain at several times the cost, and v4 additionally forbids
the reference-free path. v2 is the 32 kHz VITS decoder, it is what the plan's
664 GPU-hours were costed against, and it is the version whose language list
actually covers what we need.

LANGUAGES. `v2_languages` is zh, en, ja, ko, yue (plus `all_*` variants that
force a single-language reading, and `auto`). The plan asks for en, zh, ja, ko
*and German*, which this model has never supported; `de` raises here by name and
the runner records it as a per-language skip. The mixed codes (`zh`, `ja`, `ko`)
are chosen over `all_zh`/`all_ja`/`all_ko` deliberately: our corpus is Wikipedia
and news, so a Chinese or Korean sentence routinely carries a Latin-script
proper noun, and the `all_*` readers pronounce those character by character.

REFERENCE CLIPS MUST BE 3 TO 10 SECONDS. `_set_prompt_semantic` raises `OSError`
outside that window, and our references run five to eleven, so a fraction of
them would fail on a rule that has nothing to do with the clip's quality. Each
reference is trimmed once to a centred 9.5-second window and cached; the middle
is taken rather than the head because leading silence is the common defect in
the MLAAD clips and a reference that is half silence encodes a quieter voice.

THE SILENT-FAILURE PATH. `TTS.run` is a generator, and on an internal error it
yields one second of 16 kHz silence *before* re-raising — which a consumer that
takes only the first item would write out as a clip. Worse, two non-error paths
(empty text after preprocessing, empty audio list) yield that same silence and
return without raising at all. So the generator is drained fully, and a returned
rate that is not the model's own is treated as the failure it is.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "librosa",
    "numba",
    "soundfile",
    "ffmpeg-python",
    "tqdm",
    "PyYAML",
    "chardet",
    "psutil",
    "requests",
    "huggingface-hub",
    "safetensors",
    "sentencepiece",
    # The AR stage is a PyTorch Lightning module and reports its own accuracy.
    "pytorch-lightning>=2.4",
    "torchmetrics<=1.5",
    # Not optional despite being a plotting library: `AR/modules/lr_schedulers.py`
    # does `from matplotlib import pyplot as plt` at module scope to draw the
    # warmup curve, and `t2s_lightning_module` imports that scheduler, so the
    # inference path cannot import without it. Resolve pass 3 failed here.
    "matplotlib",
    "peft<0.18.0",
    "rotary_embedding_torch",
    "x_transformers",
    "av",
    # Chinese: normaliser, segmenter, pinyin, and the g2pW ONNX polyphone model.
    "cn2an",
    "pypinyin",
    "jieba",
    "jieba_fast",
    "opencc",
    "onnxruntime",
    # Language routing for mixed-script sentences.
    "split-lang",
    "fast_langdetect>=0.3.1",
    # English.
    "g2p_en",
    "nltk",
    "wordsegment",
    # Japanese. Source-only on PyPI; needs cmake, which is installed on this host.
    "pyopenjtalk>=0.4.1",
    # Korean.
    "g2pk2",
    "ko_pron",
    "jamo",
    "python_mecab_ko",
    # The repo asks for >=4.51,<5; 4.51.3 is the version already proven in the
    # other isolated envs here. Pinned, hence `ISOLATED_ENV`.
    "transformers==4.51.3",
]

# `numpy<2.0`, `librosa==0.10.2` and `transformers<5` between them cannot live in
# the shared venv beside vLLM. Left out of the list: `funasr`, `modelscope` and
# `ctranslate2` (the dataset-labelling ASR tools), `gradio`/`fastapi`/
# `tensorboard` (the web UI), and `ToJyutping` (Cantonese, which we do not
# generate — `cleaner.py` imports the language module by name, so an unused one
# costs nothing).
ISOLATED_ENV = True

# Only this checkout, and that is the whole point. Undeclared, `source_clone_dirs()`
# hands a recipe all ~60 clones, and GPT-SoVITS imports by bare top-level name at
# every level — `tools`, `models`, `text`, `module`, `AR`, `sv`, `process_ckpt`.
# Three of those are names other checkouts also own. `Bert-VITS2` and `ChatTTS`
# both ship a `tools` package with an `__init__.py`, so they beat GPT-SoVITS's to
# `from tools.i18n.i18n import I18nAuto`; and `Bert-VITS2/models.py` beats
# `tools/AP_BWE_main/models/` to `from models.model import APNet_BWE_Model`, which
# `audio_sr.py` reaches for after appending its own directory to the *end* of the
# path. Resolve pass 5 died on the first of those and, once it was fixed, on the
# second. Narrowing the fan-out ends the whole family at once, and costs nothing:
# no other clone has anything this recipe wants.
SOURCE_CLONES = ["GPT-SoVITS"]

import atexit
import fcntl
import hashlib
import os
import shutil
import sys
import tempfile
import threading
from contextlib import contextmanager

_WEIGHTS_REPO = "lj1995/GPT-SoVITS"

# Exactly the v2 stack. Downloading the whole repo would pull v1, v3, v4, two
# v2Pro variants, both discriminators and a BigVGAN — about 8 GB for 2 GB of use,
# on a host with 70 GB free.
_WEIGHT_PATTERNS = [
    "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "gsv-v2final-pretrained/s2G2333k.pth",
    "chinese-hubert-base/*",
    "chinese-roberta-wwm-ext-large/*",
]

_T2S_WEIGHTS = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
_VITS_WEIGHTS = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
_HUBERT_DIR = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
_ROBERTA_DIR = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
_G2PW_DIR = "GPT_SoVITS/text/G2PWModel"

# v2's VITS decoder. Read back off the loaded checkpoint too; this is the value
# a mismatch is checked against.
_SAMPLE_RATE = 32000

# ISO 639-1 -> the reader `TTS_Config.v2_languages` accepts. See "LANGUAGES".
_LANGUAGES = {"en": "en", "zh": "zh", "ja": "ja", "ko": "ko", "yue": "yue"}

# Asked for by the plan, never supported by any GPT-SoVITS release.
_MISSING_LANGUAGES = ("de",)

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# The 3-10 s window `_set_prompt_semantic` enforces, with a margin either side so
# a resampling rounding difference cannot land us on the boundary.
_REF_MIN_SEC = 3.2
_REF_MAX_SEC = 9.5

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
    def __init__(self, tts, root, sample_rate):
        self.tts = tts
        self.root = root
        self.sample_rate = sample_rate
        self.refs: dict = {}          # source clip path -> trimmed copy
        self.scratch = tempfile.mkdtemp(prefix="gptsovits_ref_")
        # `os.chdir` is process-wide, so two threads in one worker must not be
        # inside `_in_root` at once. The pool runs instances in separate
        # processes today; a recipe should not depend on that.
        self.lock = threading.RLock()
        atexit.register(shutil.rmtree, self.scratch, True)

    @contextmanager
    def in_root(self):
        with self.lock:
            previous = os.getcwd()
            os.chdir(self.root)
            try:
                yield
            finally:
                os.chdir(previous)


def _clone_root() -> str:
    """The GPT-SoVITS checkout, and `<root>/GPT_SoVITS` onto `sys.path`.

    Identified by the file that has to exist rather than by directory name, so a
    checkout under any name works and a same-named directory that is not a
    GPT-SoVITS clone is not mistaken for one.
    """
    marker = os.path.join("GPT_SoVITS", "TTS_infer_pack", "TTS.py")
    candidates = list(sys.path)
    # The cache layout, for a bare `python -c "import recipe"` outside the pool:
    # recipes live in `.cache/tts_recipes/`, clones in `.cache/git_src/`.
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(os.path.dirname(here), "git_src", "GPT-SoVITS"))

    for entry in candidates:
        if entry and os.path.isfile(os.path.join(entry, marker)):
            root = os.path.abspath(entry)
            inner = os.path.join(root, "GPT_SoVITS")
            for path in (inner, root):
                # Removed before inserting rather than skipped when already
                # present. `source_clone_dirs()` has appended this checkout
                # alphabetically, which puts it behind `Bert-VITS2` and
                # `ChatTTS` — and both of those ship a top-level `tools`
                # package of their own, with an `__init__.py`, so they are
                # regular packages that win outright rather than namespace
                # packages that would merge. `process_ckpt.py` then does
                # `from tools.i18n.i18n import I18nAuto` and gets Bert-VITS2's
                # `tools`, which has no `i18n`; that is how resolve pass 5 lost
                # this row, with a `ModuleNotFoundError` that names neither
                # clone. Being on the path is not the same as being in front of
                # the checkouts that shadow you.
                while path in sys.path:
                    sys.path.remove(path)
                sys.path.insert(0, path)
            return root

    raise RuntimeError(
        "no GPT-SoVITS checkout on sys.path; the recipe needs the GitHub repo, "
        "not just the Hub weights (expected a directory containing "
        f"{marker!r})"
    )


@contextmanager
def _exclusive(root: str, name: str):
    """A cross-process lock, for work several instances would otherwise duplicate.

    Downloading 2 GB of weights and unpacking a 100 MB ONNX zip are both
    idempotent and both destructive halfway through: `download_and_decompress`
    extracts to a fixed directory and then renames it, so two workers racing can
    leave a half-written model that exists — and is therefore never re-fetched.
    """
    os.makedirs(os.path.join(root, ".axory_locks"), exist_ok=True)
    handle = open(os.path.join(root, ".axory_locks", name), "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        handle.close()


def _fetch_weights(root: str) -> None:
    from huggingface_hub import snapshot_download

    target = os.path.join(root, "GPT_SoVITS", "pretrained_models")
    with _exclusive(root, "weights"):
        # `local_dir` reproduces the repo's tree, which is already exactly the
        # layout `TTS_Config`'s defaults name — no copying or renaming.
        snapshot_download(
            repo_id=_WEIGHTS_REPO,
            allow_patterns=_WEIGHT_PATTERNS,
            local_dir=target,
            token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
        )

    for relative in (_T2S_WEIGHTS, _VITS_WEIGHTS, _HUBERT_DIR, _ROBERTA_DIR):
        if not os.path.exists(os.path.join(root, relative)):
            raise RuntimeError(
                f"{_WEIGHTS_REPO} did not provide {relative}; refusing to let "
                "TTS_Config fall back to a different model version"
            )

    # `text/LangSegmenter/langsegmenter.py` repoints `fast_langdetect`'s cache at
    # `pretrained_models/fast_langdetect` at import, and `fast_langdetect`'s
    # downloader raises `FileNotFoundError: Cache directory not found` rather
    # than creating it — so the 126 MB fastText model is never fetched and the
    # first clip dies inside `split_lang`, several frames below anything that
    # names GPT-SoVITS. The directory is not in the weights repo (it is a
    # runtime download from fasttext.cc), so nothing above creates it either.
    os.makedirs(os.path.join(target, "fast_langdetect"), exist_ok=True)


def _fetch_g2pw(root: str) -> None:
    """Pre-materialise the Chinese polyphone model.

    Otherwise the first Chinese clip pays for it mid-request, and every instance
    that starts at the same time pays for it at the same time, into the same
    directory. Chinese is 20% of this model's plan, so it is not speculative.
    """
    if os.path.isdir(os.path.join(root, _G2PW_DIR)):
        return
    with _exclusive(root, "g2pw"):
        if os.path.isdir(os.path.join(root, _G2PW_DIR)):
            return
        from text.g2pw.onnx_api import download_and_decompress

        download_and_decompress(_G2PW_DIR)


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

    `text/english.py` phonemises through `g2p_en`, whose `__call__` runs
    `nltk.pos_tag` and looks up CMUdict, and a fresh venv has neither. Left to
    the first clip it surfaces as `LookupError` mid-probe rather than at load.
    Both tagger names are tried because the `_eng` suffix arrived in NLTK
    3.8.2 and which one is requested depends on the version resolved here.

    The shared cache directory rather than this venv's own, so that the copy
    MeloTTS and TinyTTS already unpacked counts and nothing is fetched twice —
    and the same file lock they use, because it only works if every writer
    into that directory takes it.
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
                try:
                    nltk.download(corpus, download_dir=_NLTK_DIR, quiet=True,
                                  raise_on_error=True)
                except Exception:
                    continue
        finally:
            socket.setdefaulttimeout(previous)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    del hf_model_id  # the version decides the checkpoints, not the id we are given

    _ensure_nltk()
    root = _clone_root()
    _fetch_weights(root)

    # `text/chinese2.py` reads this at import to find the BERT that g2pW's
    # tokeniser needs, defaulting to a path relative to the cwd. Absolute here,
    # so that one piece survives even if something later changes directory.
    os.environ.setdefault("bert_path", os.path.join(root, _ROBERTA_DIR))

    use_cuda = str(device).startswith("cuda")
    config = {
        "custom": {
            "device": str(device) if use_cuda else "cpu",
            # v2 is trained and released in fp16; the decoder is the bulk of the
            # cost and halves with it.
            "is_half": use_cuda,
            "version": "v2",
            "t2s_weights_path": os.path.join(root, _T2S_WEIGHTS),
            "vits_weights_path": os.path.join(root, _VITS_WEIGHTS),
            "bert_base_path": os.path.join(root, _ROBERTA_DIR),
            "cnhuhbert_base_path": os.path.join(root, _HUBERT_DIR),
        }
    }

    previous = os.getcwd()
    os.chdir(root)
    try:
        from TTS_infer_pack.TTS import TTS, TTS_Config

        pipeline = TTS(TTS_Config(config))
        rate = int(pipeline.configs.sampling_rate)
        if rate != _SAMPLE_RATE:
            raise RuntimeError(
                f"expected the v2 decoder at {_SAMPLE_RATE} Hz, got {rate} — the "
                "checkpoint is not the one this recipe was written against"
            )
        _fetch_g2pw(root)
    finally:
        os.chdir(previous)

    return _Runtime(pipeline, root, rate)


def _reference(runtime, clip_path: str) -> str:
    """A copy of the reference inside the 3-10 s window, made once per clip."""
    with runtime.lock:
        cached = runtime.refs.get(clip_path)
        if cached is not None and os.path.isfile(cached):
            return cached

    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(clip_path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if samples.size == 0:
        raise RuntimeError(f"reference clip {clip_path} is empty")

    limit = int(_REF_MAX_SEC * rate)
    if samples.size > limit:
        start = (samples.size - limit) // 2
        samples = samples[start:start + limit]

    floor = int(_REF_MIN_SEC * rate)
    if samples.size < floor:
        # Below three seconds the encoder refuses the clip outright, so a short
        # reference is repeated rather than dropped: it is the same voice either
        # way, and dropping it would cost the language its only speaker.
        repeats = -(-floor // samples.size)
        samples = np.tile(samples, repeats)[:floor + int(0.1 * rate)]

    digest = hashlib.sha256(os.path.abspath(clip_path).encode("utf-8")).hexdigest()[:16]
    trimmed = os.path.join(runtime.scratch, f"{digest}.wav")
    sf.write(trimmed, samples, rate)

    with runtime.lock:
        runtime.refs[clip_path] = trimmed
    return trimmed


def _prompt_text(clip_path: str) -> str:
    """The reference's transcript, if the framework wrote one beside it.

    Optional by design: GPT-SoVITS clones from audio alone, and the transcript
    only sharpens the prosody match. Eleven of our languages have no transcribed
    references at all, and refusing those would be a self-inflicted gap.
    """
    sidecar = os.path.splitext(clip_path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        return ""
    with open(sidecar, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    requested = (language or "").strip().lower()
    code = "zh" if requested in _UNSPECIFIED else requested.split("_")[0][:3]
    reader = _LANGUAGES.get(code) or _LANGUAGES.get(code[:2])
    if reader is None:
        raise RuntimeError(
            f"GPT-SoVITS v2 has no reader for language {code!r}"
            + (" (known gap)" if code in _MISSING_LANGUAGES else "")
        )

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "GPT-SoVITS clones from a reference clip; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    out_wav = os.path.abspath(out_wav)
    reference = _reference(runtime, candidate)
    prompt = _prompt_text(candidate)

    # Sampling is on by default and there is no way to turn it off, so the seed
    # is derived from the text: a resumed run regenerates the clip it lost
    # identically instead of producing a second, slightly different take.
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

    inputs = {
        "text": text,
        "text_lang": reader,
        "ref_audio_path": reference,
        "prompt_text": prompt,
        # Same language as the target: the framework draws references from the
        # language it is generating, so this is a statement of fact, not a guess.
        "prompt_lang": reader if prompt else "",
        "text_split_method": "cut1",
        "batch_size": 1,
        "speed_factor": 1.0,
        "seed": digest % (2 ** 31 - 1),
        "parallel_infer": True,
        "split_bucket": True,
        "return_fragment": False,
        "streaming_mode": False,
    }

    chunks = []
    rate = None
    with runtime.in_root():
        # Drained, not `next()`-ed: see "THE SILENT-FAILURE PATH". The generator
        # re-raises its internal exception only on the iteration after it yields
        # its placeholder silence.
        for chunk_rate, chunk in runtime.tts.run(inputs):
            rate = int(chunk_rate)
            array = np.asarray(chunk).reshape(-1)
            if array.size:
                chunks.append(array)

    if rate is None or not chunks:
        raise RuntimeError("GPT-SoVITS returned no audio")
    if rate != runtime.sample_rate:
        raise RuntimeError(
            f"GPT-SoVITS yielded {rate} Hz where the decoder runs at "
            f"{runtime.sample_rate} Hz — this is its placeholder for a request "
            "it could not synthesise"
        )

    sf.write(out_wav, np.concatenate(chunks).astype(np.int16), rate)
    return rate
