"""NeuTTS Air — hand-written recipe.

`config.json` says `Qwen2ForCausalLM`, so the Auto* classes load it without
complaint and hand back a text model — the same trap as Orpheus. The tokens it
emits are `<|speech_NNNN|>` strings that only mean anything to NeuCodec, so
nothing auto-wired: there was no architecture error to catch, just a language
model answering the wrong question.

ISOLATED ENV, NOT NEGOTIABLE. `neutts` declares `transformers==5.1.0` — an exact
pin on a protected package. Installing it into the shared venv would drag the
whole catalog's transformers back a minor version, which is precisely the
failure the shared-venv constraints exist to prevent.

THE PACKAGE, NOT A REIMPLEMENTATION. Unlike Orpheus, `neutts` is a clean library
rather than a streaming server: `encode_reference` gives codes, `infer` gives a
waveform, and the codec, chat template and speech-token regex all live behind
those two calls. There is nothing to unpick, so this recipe is thin.

ENGLISH ONLY. `BACKBONE_LANGUAGE_MAP` in `neutts/neutts.py` maps
`neuphonic/neutts-air` to `en-us`, and the German, French and Spanish variants
are separate `neutts-nano-*` checkpoints. The phonemizer language is derived
from the backbone repo, so asking this one for another language does not even
change the phoneme set — it would read foreign text with English phonemes.

REFERENCE TRANSCRIPT REQUIRED. `infer(text, ref_codes, ref_text)` takes the
prompt transcript as a third positional argument and there is no default: the
chat template puts the reference text and the target text in one turn and the
model reads them as a single utterance. So this row is `needs_ref_text=True` and
the generator narrows it to languages where a transcribed reference exists.

WATERMARKED, UNAVOIDABLY. `_load_watermarker` builds a
`perth.PerthImplicitWatermarker` and `infer` applies it to every waveform before
returning. `resemble-perth` is a hard dependency of the package, so the
warn-and-skip branch only fires on a broken install; a clip that skipped the
watermark would be the anomaly. Same situation as Chatterbox — recorded here so
the dataset's provenance is not a surprise later.

ESPEAK-NG IS A SYSTEM DEPENDENCY. `phonemizer` binds the shared library, which
pip cannot supply. It is already installed here (`/usr/bin/espeak-ng`); a host
without it fails at load with phonemizer's own error rather than silently
producing nothing.

NO BATCH API. `infer` takes one string and one reference. The backbone is 0.5B,
so throughput on this row comes from the instance ladder.
"""
# `neutts` pins `transformers==5.1.0`, `librosa==0.11.0`, `soundfile==0.13.1`
# and `resemble-perth==1.0.1`, and pulls `neucodec` for the codec. Listing torch
# lets `tts_env` swap in a build with sm_120 kernels after the install.
#
# torchao is pinned because `neucodec.codec_decoder_vocos` imports
# `torchtune.modules.RotaryPositionalEmbeddings`, and importing `torchtune` at
# all runs an `__init__` that walks down to `torchao.dtypes.nf4tensor`. That
# module was deleted in torchao 0.15 and torchtune is archived, so the resolved
# latest fails the import outright — `ModuleNotFoundError: No module named
# 'torchao.dtypes.nf4tensor'`, several frames inside someone else's package and
# with nothing in it to suggest a version pin. 0.14.0 is the newest that works;
# 0.12.0 fails a torch-version check on the other side.
#
# `datasets` is floored for the same reason one step further along that import:
# torchtune's `__init__` also reaches `torchtune.datasets.multimodal`, which does
# `from datasets import load_dataset`. Nothing here declares a `datasets` version,
# and `neutts`'s `transformers==5.1.0` conflicts with every modern release's
# metadata, so the resolver backtracks to `datasets==1.1.1` — a 2020 build that
# calls `pyarrow.PyExtensionType`, removed in pyarrow 21. Flooring it lands on
# 5.0.1, which has no transformers dependency at all and so no conflict. None of
# this code is used; it is on the path from `import neucodec` to a rotary
# embedding class.
PIP_PACKAGES = [
    "neutts",
    "torch",
    "torchao==0.14.0",
    "datasets>=4.0",
    "soundfile",
]

# See the docstring: an exact pin on a protected package.
ISOLATED_ENV = True

import os

_CODEC_REPO = "neuphonic/neucodec"
_SUPPORTED = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, rate):
        self.model = model
        self.rate = rate
        # `encode_reference` resamples to 16 kHz and runs a NeuCodec encode. The
        # planner rotates over a handful of clips per language, so the same few
        # paths come back for thousands of clips.
        self._codes = {}

    def codes(self, path: str):
        if path not in self._codes:
            self._codes[path] = self.model.encode_reference(path)
        return self._codes[path]


def _language(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists.
        return "en"
    code = requested.split("-")[0]
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"neuphonic/neutts-air is the English checkpoint and cannot speak "
            f"{language!r}; the German, French and Spanish variants are "
            "separate neutts-nano repos"
        )
    return code


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "NeuTTS Air is a zero-shot cloner and needs a reference clip; got "
            f"voice_id={voice_id!r}"
        )
    return path


def _reference_text(path: str) -> str:
    """The reference transcript, from the `.txt` sidecar beside the clip.

    Mandatory: `infer` has no default for `ref_text`, and passing an empty
    string would leave the chat template claiming the reference audio says
    nothing, which the model reads as part of the utterance it is continuing.
    """
    sidecar = os.path.splitext(path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"NeuTTS Air needs the reference transcript and {path} has no .txt "
            "sidecar"
        )
    with open(sidecar, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise RuntimeError(f"the transcript beside {path} is empty")
    return text


def load(hf_model_id: str, device: str):
    from neutts import NeuTTS

    target = device if str(device).startswith("cuda") else "cpu"
    model = NeuTTS(
        backbone_repo=hf_model_id,
        backbone_device=target,
        codec_repo=_CODEC_REPO,
        codec_device=target,
    )
    # A constant on the class rather than a config value, but read rather than
    # hard-coded so a future checkpoint at another rate is not written as 24 kHz.
    return _Runtime(model, int(model.sample_rate))


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    _language(language)
    path = _reference_for(voice_id)
    wav = runtime.model.infer(text, runtime.codes(path), _reference_text(path))

    samples = np.asarray(wav, dtype="float32").squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("NeuTTS Air produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate
