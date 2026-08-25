"""SoproTTS — 135M dilated convs over Mimi codes, English zero-shot cloning.

A side project trained on one L40S for about $100, and the smallest cloning
model in this run by an order of magnitude. Not a transformer: stacked WaveNet-
style dilated convolutions with thin cross-attention layers into the text, an
autoregressive stage over Mimi's first codebook and a non-autoregressive stage
for the rest. Output is 24 kHz through `kyutai/mimi`.

THE CATALOG SAID PRESET; IT IS CLONE-ONLY. `encode_reference` raises
"SoproTTS requires a reference" when neither `ref_audio_path` nor
`ref_tokens_tq` is given — there are no shipped voices and no unconditional
path. The row is corrected rather than worked around, and it needs an English
MLAAD reference like the other cloning rows.

ONE PIP PACKAGE, NO SOURCE CLONE. `sopro` is on PyPI (1.5.0) with a small,
unpinned dependency set, and `SoproTTS.from_pretrained` pulls the Hub snapshot
itself — weights, config embedded in the safetensors header, and the Llama-3.2
tokenizer files bundled in the repo, so nothing gated is touched. That makes
this one of the cheapest environments in the catalog.

soundfile IS ALREADY THE DEFAULT. `sopro.audio.load_audio_file` prefers
soundfile and only falls back to torchaudio, and `save_audio` does the same, so
torchaudio 2.11's TorchCodec requirement never comes up. torchaudio is still
installed because `resample` needs `torchaudio.functional` when a reference is
not already at 24 kHz — which MLAAD's 16 kHz clips are not.

REFERENCE LENGTH IS HANDLED UPSTREAM. The model card asks for 3-12 s.
`encode_reference` defaults to `ref_seconds=12.0` and centre-crops anything
longer, so only the lower bound has to be enforced here.

SAMPLING IS SEEDED FROM THE TEXT. Generation is stochastic (`temperature=1.05`,
`top_p=0.9`, upstream's defaults, kept). Seeding the RNG from a hash of the
text makes a resume or a retry reproduce the clip it was going to produce
anyway, without collapsing the corpus onto one sample per model.

en only — Emilia-YODAS, LibriTTS-R, Common Voice 22 and MLS, all English, and
the author lists more languages as future work.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "sopro>=1.5.0",
    "transformers>=4.46.0",
    "huggingface_hub>=0.23",
    "safetensors>=0.4.3",
    "sentencepiece>=0.1.99",
    "soundfile>=0.12.1",
    "numpy>=1.23",
    "tqdm",
]

ISOLATED_ENV = True

# `requires-python = ">=3.9"`; nothing here needs anything newer than the
# default, and 3.11 has wheels for the whole set.
PYTHON_VERSION = "3.11"

SOURCE_CLONES = []


import hashlib
import os

_WEIGHTS_REPO = "samuel-vitorino/sopro"

# `sopro.constants.TARGET_SR`, and Mimi's native rate.
_SAMPLE_RATE = 24000

_SUPPORTED = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# The model card's lower bound. There is no upper bound to enforce: the encoder
# centre-crops to 12 s on its own.
_MIN_REF_SEC = 3.0

# Upstream's defaults, from `SoproTTS.synthesize`. 400 frames at 12.5 fps is
# 32 s, well past anything this pipeline asks for, and the author warns the
# model hallucinates beyond it.
_TOP_P = 0.9
_TEMPERATURE = 1.05
_MAX_FRAMES = 400


class _Runtime:
    def __init__(self, tts):
        self.tts = tts
        self.rate = _SAMPLE_RATE


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and both the
    # dilated stacks and Mimi's encoder are convolutional.
    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO

    from sopro import SoproTTS

    # `from_pretrained` passes this straight to `torch.device`; the pool gives
    # each worker one visible card, so plain "cuda" is that card.
    target = "cpu" if str(device).startswith("cpu") else "cuda"
    tts = SoproTTS.from_pretrained(repo, device=target)

    return _Runtime(tts)


def _reference(voice_id: str) -> str:
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            f"SoproTTS clones from a reference clip and ships no preset voices; "
            f"voice_id was {voice_id!r}, which is not a readable file"
        )
    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"SoproTTS wants at least {_MIN_REF_SEC:.0f}s"
        )
    return candidate


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(f"SoproTTS is English only; asked for {language!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("SoproTTS was handed empty text")

    reference = _reference(voice_id)

    # Reproducible across resumes and retries; see the docstring.
    torch.manual_seed(int.from_bytes(hashlib.sha1(body.encode("utf-8")).digest()[:4], "big"))

    produced = runtime.tts.synthesize(
        body,
        ref_audio_path=reference,
        max_frames=_MAX_FRAMES,
        top_p=_TOP_P,
        temperature=_TEMPERATURE,
    )

    samples = np.asarray(
        produced.detach().to("cpu", torch.float32).numpy(), dtype=np.float32
    ).squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size < runtime.rate // 20:
        raise RuntimeError(
            f"SoproTTS returned {samples.size} samples for {len(body)} characters"
        )

    sf.write(out_wav, samples, runtime.rate)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("SoproTTS wrote no usable audio")
    return runtime.rate
