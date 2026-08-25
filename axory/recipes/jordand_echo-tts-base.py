"""Echo-TTS — hand-written recipe. 13.3 hours of English.

A 1.6 B-parameter flow-matching DiT over Fish Speech S1-DAC latents, with a
separate 14-layer text tower (byte-level, 256-entry vocabulary) and a separate
14-layer speaker tower that reads the reference clip through the same
autoencoder. Nothing about it is a `transformers` model — there is no
`config.json` on `jordand/echo-tts-base` at all, only `pytorch_model.safetensors`
and a 330 KB `pca_state.safetensors` — so the geometry is hard-coded in
upstream's `load_model_from_hf`, and this recipe calls that function rather than
restating it.

THREE DOWNLOADS, NOT ONE. `jordand/echo-tts-base` is 5.6 GB of DiT plus the PCA
state; the autoencoder is a separate 1.87 GB at `jordand/fish-s1-dac-min`, and
without it there is no way to turn latents into audio or a reference clip into a
speaker condition. That mirror is the reason this row is doable: the upstream
Fish Speech S1 weights live in a gated repo, and `jordand/fish-s1-dac-min` is
ungated and carries only the DAC. About 7.8 GB on disk, roughly 8 GB of VRAM.

LICENCE. CC-BY-NC-SA-4.0, and doubly so: the Echo weights are released under it
and the audio *outputs* inherit it from the S1-DAC dependency, which upstream
states explicitly. This is the same non-commercial constraint Voxtral-TTS
carries and it needs to be on the record for the corpus, not just for the code.
The reference implementation itself is MIT (Apache-2.0 for `autoencoder.py`).

WHY `jordand/echo-tts-no-speaker` IS NOT USED. It is the 4.2 GB ablation with the
speaker tower removed — the catalog's second candidate, and it would give one
anonymous voice for 13.3 hours. The sheet asks for `voice="clone"` and the base
model honours it, so the base model is what loads.

SEQUENCE LENGTH IS THE WHOLE GAME. Echo generates a fixed-size latent block and
fits the text into it: 640 latents is about 30 s, the longest it saw in training.
Ask for 640 and a five-second sentence costs the same compute as a thirty-second
one, because every diffusion step runs over all 640 positions. Ask for too few
and the model silently renders only a prefix of the text — and this project has
no ASR pass to catch that, so a truncated clip would ship.

So `_latents_for` sizes the block from the text at the plan's own 150 wpm, adds
`_LENGTH_MARGIN` of headroom, and rounds up; and then `find_flattening_point` is
used as the check rather than just as a trimmer. When the model finishes early it
drives the latents flat and the flattening point lands before the end of the
block — that is proof the whole prompt was spoken. When it does not flatten, the
block was too small, and the recipe retries once at the full 640 before giving
up. A clip that still does not flatten raises, so it lands in `_rejected/` with a
reason instead of in the corpus with half a sentence.

THE TORCHCODEC STUB. `inference.py` opens with `from torchcodec.decoders import
AudioDecoder` and uses it in exactly one function, `load_audio`, to read the
reference clip. torchcodec is a 200 MB wheel that wants a matching FFmpeg and
that this project has spent real effort avoiding elsewhere; the references here
are plain WAV that soundfile reads in a line. So a stub module goes into
`sys.modules` before the import, the same trick the TinyTTS recipe uses on
MeloTTS's Japanese module, and `_load_reference` replaces `load_audio` with
soundfile plus `torchaudio.functional.resample` — which is pure torch ops and
needs no codec backend.

GENERIC MODULE NAMES. The checkout's top level is `inference.py`, `model.py` and
`autoencoder.py`, and `inference.py` imports the other two by bare name, so the
clone root has to be on `sys.path` for the import to resolve. Those three names
are about as collision-prone as names get. They are imported once, at load, into
locals on the runtime object, and the worker imports nothing afterwards.

SAMPLER. `Independent-High-Speaker-CFG-Flat` from upstream's
`sampler_presets.json`: 40 Euler steps, text CFG 3.0, speaker CFG 8.0 applied
over t in [0.5, 1.0], truncation 0.8 with temporal score rescaling at k=1.2,
sigma=3.0. The high speaker guidance is the preset that holds the reference
voice, which is what this row is for. `speaker_kv_scale` ("Force Speaker") is
left off: upstream warns it introduces artefacts, and it is a manual repair for
one-off out-of-distribution prompts rather than something to run over a corpus.

`rng_seed` is derived from the clip text, so a resume after a crash regenerates
the same audio instead of a different take.

TEXT FORMAT. Byte-level UTF-8, WhisperD conventions: upstream's
`tokenizer_encode` normalises colons, semicolons and em-dashes to commas and
prefixes `[S1] ` for the single-speaker case. That normalisation is left on. The
text tower caps at 768 bytes, which at 150 wpm is far past the 11 s this corpus
allows, but `_MAX_TEXT_BYTES` is checked anyway because UTF-8 bytes and
characters are not the same thing.

English only. The tokenizer is byte-level and would accept anything, but the
model is trained on WhisperD-transcribed English and the card claims nothing
else.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "safetensors",
    "einops",
    "soundfile",
    "huggingface-hub",
    # Deliberately absent: `torchcodec` (see "THE TORCHCODEC STUB") and
    # `gradio` (web UI only).
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES = ["echo-tts"]

import hashlib
import math
import os
import sys
import threading
import types

_REPO_URL = "https://github.com/jordandare/echo-tts.git"
_CLONE_NAME = "echo-tts"
_CLONE_PROBE = "inference.py"

_DEFAULT_REPO = "jordand/echo-tts-base"
_AE_REPO = "jordand/fish-s1-dac-min"

_SAMPLE_RATE = 44100

# The S1-DAC downsamples by 2048, so one latent is 2048/44100 s = 46.4 ms and
# 640 latents is 29.7 s. Upstream's own numbers.
_AE_DOWNSAMPLE = 2048
_MAX_LATENTS = 640
_LATENT_HZ = _SAMPLE_RATE / _AE_DOWNSAMPLE

# See "SEQUENCE LENGTH IS THE WHOLE GAME". 150 wpm is the plan's own rate
# (`words = hours * 9000`); the margin covers slower deliveries and the pause
# the model leaves before it flattens.
_WORDS_PER_MINUTE = 150.0
_LENGTH_MARGIN = 1.6
_MIN_LATENTS = 96

# 0.7 s. Below this the model fell silent immediately rather than speaking, which
# `find_flattening_point`'s std heuristic cannot tell apart from a finished
# utterance.
_MIN_SPOKEN_LATENTS = 16

# `text_max_seq_len` from the sibling repo's `config.json`.
_MAX_TEXT_BYTES = 768

# `Independent-High-Speaker-CFG-Flat`.
_NUM_STEPS = 40
_CFG_TEXT = 3.0
_CFG_SPEAKER = 8.0
_CFG_MIN_T = 0.5
_CFG_MAX_T = 1.0
_TRUNCATION = 0.8
_RESCALE_K = 1.2
_RESCALE_SIGMA = 3.0

# Upstream conditions on up to five minutes; it also says ten seconds or less
# works well, and every clip under `work/refspk` is shorter than that. The floor
# is one patch of the speaker tower (`speaker_patch_size` 4) plus slack — below
# that `get_speaker_latent_and_mask` truncates the condition to nothing.
_MIN_REF_SEC = 0.5
_MAX_REF_SEC = 60.0

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, inference, model, fish_ae, pca_state, device):
        self.inference = inference
        self.model = model
        self.fish_ae = fish_ae
        self.pca_state = pca_state
        self.device = device
        self.lock = threading.Lock()
        # reference wav path -> (speaker_latent, speaker_mask)
        self.speakers: dict = {}


def _git_src() -> str:
    """The directory `source_clone_dirs` checks clones out into."""
    for entry in sys.path:
        marker = f"{os.sep}git_src{os.sep}"
        if marker in (entry or ""):
            return entry.split(marker)[0] + marker.rstrip(os.sep)
    return os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        "axory_src",
    )


def _ensure_clone() -> str:
    """Return the checkout root, cloning it if the framework has not."""
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            root = os.path.abspath(entry)
            break
    else:
        import subprocess

        base = _git_src()
        os.makedirs(base, exist_ok=True)
        root = os.path.join(base, _CLONE_NAME)
        if not os.path.isfile(os.path.join(root, _CLONE_PROBE)):
            print(f"  [echo] cloning {_REPO_URL}")
            subprocess.check_call(["git", "clone", "--depth", "1", _REPO_URL, root])
        root = os.path.abspath(root)

    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def _stub_torchcodec() -> None:
    """See "THE TORCHCODEC STUB"."""
    if "torchcodec.decoders" in sys.modules:
        return
    try:
        import torchcodec  # noqa: F401
        import torchcodec.decoders  # noqa: F401
    except Exception:
        pass
    else:
        return

    package = sys.modules.get("torchcodec") or types.ModuleType("torchcodec")
    decoders = types.ModuleType("torchcodec.decoders")

    class AudioDecoder:  # pragma: no cover - never constructed
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "torchcodec is not installed in this env on purpose; Echo-TTS "
                "reads references through soundfile (see _load_reference)"
            )

    decoders.AudioDecoder = AudioDecoder
    package.decoders = decoders
    sys.modules["torchcodec"] = package
    sys.modules["torchcodec.decoders"] = decoders


def _load_reference(path: str, device: str):
    """`inference.load_audio`, minus torchcodec. Returns (1, samples) on device."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(np.ascontiguousarray(data.T))
    # Upstream averages the channels rather than taking the first.
    audio = audio.mean(dim=0, keepdim=True)
    if int(rate) != _SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, int(rate), _SAMPLE_RATE)
    peak = audio.abs().max()
    # `torch.maximum(peak, 1.0)`: quiet clips are left alone, loud ones are
    # scaled down to unity. Verbatim from upstream.
    audio = audio / torch.maximum(peak, torch.tensor(1.0))
    return audio.to(device)


def _reference(voice_id: str) -> str:
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            f"Echo-TTS is a cloning model and has no preset voices; voice_id "
            f"was {voice_id!r}, which is not a readable file"
        )
    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.2f}s; "
            f"Echo-TTS wants at least {_MIN_REF_SEC:.1f}s"
        )
    return candidate


def _speaker(runtime, path: str):
    """Encode a reference clip to (speaker_latent, speaker_mask), cached."""
    cached = runtime.speakers.get(path)
    if cached is not None:
        return cached

    import soundfile as sf

    audio = _load_reference(path, runtime.device)
    limit = int(_MAX_REF_SEC * _SAMPLE_RATE)
    if audio.shape[1] > limit:
        audio = audio[:, :limit]

    latent, mask = runtime.inference.get_speaker_latent_and_mask(
        runtime.fish_ae, runtime.pca_state, audio.to(runtime.fish_ae.dtype),
    )
    if latent.shape[1] == 0:
        info = sf.info(path)
        raise RuntimeError(
            f"reference {os.path.basename(path)} "
            f"({info.frames / (info.samplerate or 1):.2f}s) encoded to zero "
            f"speaker latents; it is shorter than one patch of the speaker tower"
        )

    # Bounded: the pool hands a worker references from one language directory,
    # but a long run walks through all of them.
    if len(runtime.speakers) > 16:
        runtime.speakers.pop(next(iter(runtime.speakers)))
    runtime.speakers[path] = (latent, mask)
    return latent, mask


def _latents_for(text: str) -> int:
    """Size the latent block from the text. See "SEQUENCE LENGTH"."""
    words = max(1, len(text.split()))
    seconds = (words / _WORDS_PER_MINUTE) * 60.0 * _LENGTH_MARGIN
    latents = int(math.ceil(seconds * _LATENT_HZ))
    # The speaker tower patches by 4 and the DiT is happier on a round block.
    latents = int(math.ceil(latents / 8.0) * 8)
    return max(_MIN_LATENTS, min(_MAX_LATENTS, latents))


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and the S1-DAC
    # decoder is a stack of them.
    torch.backends.mkldnn.enabled = False

    _ensure_clone()
    _stub_torchcodec()

    import inference

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    on_cpu = str(device).startswith("cpu")
    # The pool gives each worker one visible card, so device 0 is that card.
    target = "cpu" if on_cpu else "cuda:0"

    model = inference.load_model_from_hf(
        repo_id=repo,
        device=target,
        # bf16 on the GPU as upstream ships it; fp32 on CPU, where bf16 matmuls
        # are emulated and slower than the thing they save.
        dtype=torch.float32 if on_cpu else torch.bfloat16,
        # `delete_blockwise_modules=True` drops the latent-encoder and the
        # latent KV projections, which only `inference_blockwise.py` uses. This
        # recipe never generates continuations.
        delete_blockwise_modules=True,
    )
    fish_ae = inference.load_fish_ae_from_hf(
        repo_id=_AE_REPO, device=target, dtype=torch.float32,
    )
    pca_state = inference.load_pca_state_from_hf(repo_id=repo, device=target)

    return _Runtime(inference, model, fish_ae, pca_state, target)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    from functools import partial

    import numpy as np
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code not in _UNSPECIFIED:
        code = code.split("_")[0][:2]
        if code != "en":
            raise RuntimeError(f"Echo-TTS is English-only; asked for {language!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("Echo-TTS was handed empty text")

    encoded = len(body.encode("utf-8")) + 6  # + the "[S1] " prefix and the bos
    if encoded > _MAX_TEXT_BYTES:
        raise RuntimeError(
            f"text is {encoded} UTF-8 bytes; Echo-TTS's text tower caps at "
            f"{_MAX_TEXT_BYTES}"
        )

    inference = runtime.inference
    speaker_latent, speaker_mask = _speaker(runtime, _reference(voice_id))
    seed = int(hashlib.sha256(body.encode("utf-8")).hexdigest()[:8], 16)

    # First pass at the estimated block, then one retry at the full 640. See
    # "SEQUENCE LENGTH IS THE WHOLE GAME" for why the flattening point is a
    # completeness check and not just a trimmer.
    attempts = [_latents_for(body)]
    if attempts[0] < _MAX_LATENTS:
        attempts.append(_MAX_LATENTS)

    audio = None
    for index, length in enumerate(attempts):
        sample_fn = partial(
            inference.sample_euler_cfg_independent_guidances,
            num_steps=_NUM_STEPS,
            cfg_scale_text=_CFG_TEXT,
            cfg_scale_speaker=_CFG_SPEAKER,
            cfg_min_t=_CFG_MIN_T,
            cfg_max_t=_CFG_MAX_T,
            truncation_factor=_TRUNCATION,
            rescale_k=_RESCALE_K,
            rescale_sigma=_RESCALE_SIGMA,
            speaker_kv_scale=None,
            speaker_kv_max_layers=None,
            speaker_kv_min_t=None,
            sequence_length=length,
        )
        with torch.inference_mode():
            latent = sample_fn(
                runtime.model, speaker_latent, speaker_mask,
                *inference.get_text_input_ids_and_mask(
                    [body], max_length=_MAX_TEXT_BYTES, device=runtime.device,
                ),
                seed,
            )
            flattening = inference.find_flattening_point(latent[0])
            if flattening >= length and index + 1 < len(attempts):
                # No silence at the end: the model ran out of block and the
                # prompt is very likely cut off. Retry with the full 640.
                continue
            if flattening >= length:
                raise RuntimeError(
                    f"Echo-TTS filled all {length} latents without falling "
                    f"silent, so the text was probably truncated"
                )
            if flattening < _MIN_SPOKEN_LATENTS:
                raise RuntimeError(
                    f"Echo-TTS fell silent after {flattening} latents "
                    f"({flattening / _LATENT_HZ:.2f}s), which is too short to be "
                    f"the {len(body.split())} words it was given"
                )
            decoded = inference.ae_decode(runtime.fish_ae, runtime.pca_state, latent)
        audio = decoded[0, :, : flattening * _AE_DOWNSAMPLE].float().cpu().numpy()
        break

    if audio is None or audio.size == 0:
        raise RuntimeError("Echo-TTS produced no audio")

    # Mono: the S1-DAC decodes to (batch, 1, samples).
    wave = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not np.isfinite(wave).all():
        raise RuntimeError("Echo-TTS produced non-finite audio")

    sf.write(out_wav, wave, _SAMPLE_RATE)
    return _SAMPLE_RATE
