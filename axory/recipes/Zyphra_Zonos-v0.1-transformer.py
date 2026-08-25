"""Zonos v0.1 — hand-written recipe.

The generated attempts failed on `HFValidationError: Repo id must be in the
form 'repo_name' or 'namespace/repo_name'` — they had resolved the Hub id to a
local snapshot directory first, which is the right instinct for a
`transformers` model and wrong here: `Zonos.from_pretrained` takes a repo id
and calls `hf_hub_download` for exactly two files itself.

Zonos is also not one call but four, and skipping any of them produces nothing:
build a speaker embedding from the reference clip, assemble a conditioning
dict, run `prepare_conditioning`, generate codes, then decode them through the
autoencoder. `generate` returns DAC codes, not audio.

The package is not pip-installed, but its dependencies are. `pip install zonos`
would pull gradio and the rest of a demo UI for a library we call four functions
in, so the code comes from the source clone under `.cache/git_src/Zonos` — which
`source_clone_dirs()` puts on every recipe worker's path — and this list names
what the clone needs to import, minus gradio.

An earlier version of this recipe listed only the handful of packages the shared
venv lacks, on the theory that `tts_env` builds same-version envs with
`--system-site-packages` and the env would therefore inherit the shared torch.
It does pass that flag, and the inheritance is real, but the parent it inherits
from is the interpreter `uv venv --python 3.12` resolves to — `/usr/bin/python3.12`
and Debian's `dist-packages` — not this project's `.venv`. The result loaded
nothing: `import torch` at the top of `load` raised `ModuleNotFoundError` inside
the worker. torch is named here for the same reason it is named in the MOSS
recipe, and left unpinned for the same reason: `tts_env.repair_torch_for_host`
replaces an env's torch when it turns out to have no sm_120 kernels, and a pin
would fight that.

Only the *transformer* variant is wired up. The hybrid one needs `mamba-ssm` and
`causal-conv1d`, which are source builds against a specific torch, and it is not
in the catalog.

Languages are eSpeak codes, not ISO ones, and `make_cond_dict` asserts on
anything outside its list of 109. `en` and `zh` in particular are not members:
they have to become `en-us` and `cmn`.
"""
# `phonemizer` needs the system espeak-ng shared library, which is already
# installed here.
PIP_PACKAGES = [
    "torch", "torchaudio", "transformers", "numpy", "safetensors", "tqdm",
    "inflect", "kanjize", "phonemizer", "sudachipy", "sudachidict-full",
    "soundfile",
]

# Its own venv: `phonemizer`, the 344 MB sudachi dictionary and Zonos's own
# transformers floor have no business in the shared one.
ISOLATED_ENV = True

import os

# Our ISO codes to the eSpeak codes `make_cond_dict` accepts. Only the ones
# that differ; anything else is passed through and validated by Zonos.
_LANGUAGE_CODES = {
    "en": "en-us",
    "zh": "cmn",
    "fr": "fr-fr",
    "pt": "pt-br",
    "no": "nb",
}

# What to use when the caller says nothing — the probe's case.
_DEFAULT_LANGUAGE = "en-us"

# Classifier-free guidance. 2.0 is the package default; `generate` asserts on
# exactly 1.0, so this is not a knob to zero out.
_CFG_SCALE = 2.0

# 86 frames per second of audio, so this is ~15 seconds — above our 11-second
# ceiling with room for the model to find its own ending.
_MAX_NEW_TOKENS = 86 * 15

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, sample_rate):
        self.model = model
        self.sample_rate = sample_rate
        # Building a speaker embedding runs the whole encoder over the clip.
        # References are reused across thousands of requests, so the second
        # request onwards should not pay for it.
        self.speakers: dict = {}


def _speaker_clone_model(device: str):
    """`SpeakerEmbeddingLDA`, built on the CPU and then moved.

    Zonos builds it lazily inside `make_speaker_embedding`, and both
    `SpeakerEmbeddingLDA.__init__` and the `SpeakerEmbedding.__init__` it calls
    wrap their bodies in `with torch.device(device)`. On torchaudio 2.9 that
    context is fatal: `logFbankCal` constructs a `MelSpectrogram`, whose
    `MelScale` calls `melscale_fbanks`, which mixes tensors it creates through
    the default-device hook with ones it does not, and the filterbank's final
    `torch.max(zero, ...)` dies on `cuda:0` against `cpu`. Building the whole
    thing under an all-CPU default and moving it afterwards sidesteps the mix
    entirely — there is nothing device-specific in the construction, only in
    where the result lands.

    `device` is also a plain attribute on both modules, read by `forward` to
    place the waveform and by `_get_resampler` to place the resampler, and
    `nn.Module.to` does not touch it. Left at "cpu" the embedding would be
    computed on the CPU with the weights on the GPU, which raises rather than
    running slowly, so both are reassigned here.
    """
    import torch
    from zonos.speaker_cloning import SpeakerEmbeddingLDA

    with torch.device("cpu"):
        clone_model = SpeakerEmbeddingLDA(device="cpu")
    clone_model = clone_model.to(device)
    clone_model.device = device
    clone_model.model.device = device
    return clone_model.eval()


def load(hf_model_id: str, device: str):
    import torch
    from zonos.model import Zonos

    torch.backends.mkldnn.enabled = False

    model = Zonos.from_pretrained(hf_model_id, device=device)
    model.eval()
    # Eagerly, not on the first clone: Zonos only ever speaks in a cloned voice,
    # so every worker needs this, and a 100 MB ResNet download in the middle of
    # the first synthesize call is a load cost billed to a clip.
    model.spk_clone_model = _speaker_clone_model(device)
    return _Runtime(model, int(model.autoencoder.sampling_rate))


def _speaker_embedding(runtime, voice_id: str):
    """The reference clip as a speaker embedding, or None if there is no clip.

    Read with soundfile rather than the `torchaudio.load` the model card uses:
    as of torchaudio 2.9 that function is a thin wrapper that raises
    `ImportError: TorchCodec is required` unless `torchcodec` is installed, and
    torchcodec means a matched FFmpeg in every isolated env for the sake of
    decoding a WAV that soundfile — already a dependency here, since Zonos
    writes its output through it — reads directly.
    """
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        return None
    if candidate in runtime.speakers:
        return runtime.speakers[candidate]

    import soundfile as sf
    import torch

    # `always_2d` then transpose: soundfile gives (frames, channels) and
    # `make_speaker_embedding` wants (channels, frames), and a mono file read
    # without it comes back one-dimensional and transposes to itself.
    samples, rate = sf.read(candidate, dtype="float32", always_2d=True)
    wave = torch.from_numpy(samples.T.copy())
    embedding = runtime.model.make_speaker_embedding(wave, rate)
    runtime.speakers[candidate] = embedding
    return embedding


def _language_code(language: str) -> str:
    code = (language or "").strip().lower()
    if not code or code in _UNSPECIFIED:
        return _DEFAULT_LANGUAGE
    return _LANGUAGE_CODES.get(code, code)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch
    from zonos.conditioning import make_cond_dict

    speaker = _speaker_embedding(runtime, voice_id)
    if speaker is None:
        raise RuntimeError(
            "Zonos clones from a reference clip; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    cond = make_cond_dict(
        text=text, speaker=speaker, language=_language_code(language),
    )
    with torch.inference_mode():
        conditioning = runtime.model.prepare_conditioning(cond)
        codes = runtime.model.generate(
            conditioning,
            max_new_tokens=_MAX_NEW_TOKENS,
            cfg_scale=_CFG_SCALE,
            progress_bar=False,
        )
        # `generate` stops at DAC codes; the waveform is one more step.
        wave = runtime.model.autoencoder.decode(codes).cpu()

    samples = wave[0].float().numpy().squeeze()
    if samples.size == 0:
        raise RuntimeError("Zonos produced an empty waveform")
    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
