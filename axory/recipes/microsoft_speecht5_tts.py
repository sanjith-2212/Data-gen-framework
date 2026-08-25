"""SpeechT5 TTS — hand-written recipe.

The one model in this catalog that `transformers` supports natively and that
still cannot be auto-wired, for a reason worth writing down: SpeechT5's decoder
is *unconditioned* on speaker unless you hand it a 512-dimensional x-vector.
`pipeline("text-to-speech", "microsoft/speecht5_tts")` builds fine and then
raises on the first call, because `generate_speech` has no default for
`speaker_embeddings` and there is nothing in the repo to supply one. So the
generic tiers get a model that loads and cannot speak, which is exactly the
shape of failure the solver reports as "no generic backend worked".

THREE REPOS, NOT ONE. The checkpoint is only the encoder-decoder; the waveform
comes from `microsoft/speecht5_hifigan`, a separate repo, and the x-vector comes
from `speechbrain/spkrec-xvect-voxceleb`, a third. None of the three is
discoverable from the others. Together they are about 700 MB.

WHY SPEECHBRAIN AND NOT THE CMU-ARCTIC EMBEDDINGS. Every tutorial for this model
reaches for `Matthijs/cmu-arctic-xvectors` and picks a row by index, which gives
you seven thousand fixed voices and no way to ask for a particular speaker. This
catalog's contract is a reference *clip*, and the x-vector extractor that
produced those embeddings is a published model, so deriving the embedding from
the clip we were handed is both closer to what the row promises — `voice="clone"`
— and one fewer arbitrary constant. `spkrec-xvect-voxceleb` is the same
architecture and dimensionality the checkpoint was trained against; anything else
would be 512 numbers from the wrong distribution.

The x-vector must be L2-normalised. Upstream's training data was, the model is
sensitive to the scale, and an unnormalised vector produces speech that is
recognisably a voice and recognisably the wrong one — the sort of defect that
passes every automated check we run.

NO PRESET FALLBACK. A missing reference raises rather than substituting a stock
voice, because a silent substitution would put clips into the dataset labelled
with a speaker they are not. The row is English-only and English reference
audio is the one thing this corpus never runs short of.

SIXTEEN KILOHERTZ, and that is the model's ceiling, not a setting. `SpeechT5HifiGan`
is trained at 16 kHz; the processor reports it and this recipe passes it back
rather than writing the number down.

THE DECODER SOMETIMES DOES NOT STOP. There is no length penalty and no EOS — the
loop runs until a learned stop token crosses 0.5 or until a hard cap, and on
occasional inputs the stop token simply never fires. Twenty corpus lines came
back between 2.5 s and 10.1 s, all plausible; the resolve pass's two-clip sample
caught one that ran to 19.6 s, which is `maxlenratio=20.0` exactly — the cap, not
a long sentence. See `_MAXLENRATIO` for what is done about it.
"""
# Everything but `speechbrain` is already in the shared venv, and none of it is
# pinned here, so `ensure_pip` filters the lot out before the protected-package
# check. `speechbrain` declares `torch>=1.9`, which the installed 2.13 already
# satisfies, so nothing is downgraded and this can stay out of an isolated env.
PIP_PACKAGES = ["transformers", "torch", "soundfile", "numpy", "speechbrain"]

# Nothing is imported from a checkout, and `.cache/git_src` has several clones
# with a top-level `models.py` or `utils.py` that would shadow speechbrain's.
SOURCE_CLONES = []


import os

# The vocoder and the x-vector extractor, neither of which is referenced by the
# TTS repo's config.
_VOCODER_REPO = "microsoft/speecht5_hifigan"
_XVECTOR_REPO = "speechbrain/spkrec-xvect-voxceleb"

# What `spkrec-xvect-voxceleb` was trained at, and what SpeechT5's own feature
# extractor uses. The clip is resampled to it before either sees it.
_XVECTOR_SAMPLE_RATE = 16000

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# The decoder's hard stop, in the units `generate_speech` takes: it runs at most
# `input_tokens * maxlenratio / reduction_factor` steps, and every step is
# `reduction_factor` mel frames of 256 samples, so the cap works out to
# `maxlenratio * 0.016` seconds of audio per input token.
#
# Upstream's 20.0 is therefore 0.32 s per character. Measured over 120 English
# corpus lines the model's real output ran 0.053-0.152 s per character (mean
# clip 5.2 s, which is the length this corpus is aimed at), so the default
# leaves room for twice the longest legitimate output before anything
# intervenes — which is how a runaway reaches 19.6 s and burns the compute for
# six clips producing one. 14.0 is 0.224 s per character: 47 % above the worst
# real ratio in that sample, so it cannot truncate ordinary speech, and it
# bounds the damage when the stop token misfires. The same 120 lines produced
# zero cap hits, so this is a tail case and not a tax on the common path.
#
# Lowering it is only half the fix, because a truncated clip is *worse* than a
# long one — it ends mid-word, and at 12.0 it would land near enough to the
# expected length to pass the duration validator and enter the dataset. So the
# cap is also detected: `_MEL_SAMPLES_PER_STEP` lets `synthesize` recompute the
# ceiling and reject anything that reached it, with a reason that says the
# decoder never stopped rather than the clip merely being long.
_MAXLENRATIO = 14.0

# `reduction_factor` (2) mel frames per decoder step, times the HiFi-GAN
# `upsample_rates` product (4*4*4*4 = 256) samples per frame. Both are read back
# off the loaded configs at `load()` rather than trusted from here.
_MEL_SAMPLES_PER_STEP = 512


class _Runtime:
    def __init__(self, processor, model, vocoder, encoder, sample_rate,
                 samples_per_step):
        self.processor = processor
        self.model = model
        self.vocoder = vocoder
        self.encoder = encoder
        self.sample_rate = sample_rate
        # See `_MAXLENRATIO`: how many output samples one decoder step is worth,
        # which is what turns the step cap into a sample count to compare with.
        self.samples_per_step = samples_per_step
        # A worker reuses a handful of reference clips across thousands of
        # requests, and running the x-vector network is not free.
        self.embeddings: dict = {}


def _speechbrain_savedir() -> str:
    """Where the x-vector checkpoint is unpacked.

    `EncoderClassifier.from_hparams` defaults `savedir` to `./pretrained_models/`
    *relative to the current working directory* and then symlinks the Hub cache
    into it. A worker's cwd is the repository root, so the default would litter
    the checkout — and, worse, two workers starting at once would race on the
    same directory. Anchored to the HF cache instead, which is where the eviction
    logic already looks when disk runs short.
    """
    root = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(root, "speechbrain", "spkrec-xvect-voxceleb")


def load(hf_model_id: str, device: str):
    import torch
    from transformers import (
        SpeechT5ForTextToSpeech,
        SpeechT5HifiGan,
        SpeechT5Processor,
    )

    # HiFi-GAN is a stack of wide CPU convolutions and this host SIGFPEs on
    # those at 128 channels or more. The GPU path never touches mkldnn; this is
    # for the CPU fallback and the bare probe.
    torch.backends.mkldnn.enabled = False

    on_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    target = device if on_gpu else "cpu"

    processor = SpeechT5Processor.from_pretrained(hf_model_id)
    model = SpeechT5ForTextToSpeech.from_pretrained(hf_model_id).to(target).eval()
    vocoder = SpeechT5HifiGan.from_pretrained(_VOCODER_REPO).to(target).eval()

    from speechbrain.inference.speaker import EncoderClassifier

    encoder = EncoderClassifier.from_hparams(
        source=_XVECTOR_REPO,
        savedir=_speechbrain_savedir(),
        run_opts={"device": str(target)},
    )
    rate = int(getattr(processor.feature_extractor, "sampling_rate",
                       _XVECTOR_SAMPLE_RATE))

    # Read back rather than assumed, so the arithmetic in `synthesize` follows
    # the checkpoint if either config ever changes.
    reduction = int(getattr(model.config, "reduction_factor", 2) or 2)
    hop = 1
    for factor in getattr(vocoder.config, "upsample_rates", None) or (256,):
        hop *= int(factor)
    samples_per_step = reduction * hop or _MEL_SAMPLES_PER_STEP

    return _Runtime(processor, model, vocoder, encoder, rate, samples_per_step)


def _load_mono_16k(path: str):
    """The clip as mono float32 at 16 kHz.

    Linear interpolation, deliberately: this is about to be reduced to a
    512-number speaker summary, and pulling scipy or torchaudio in for a
    difference that survives neither the TDNN nor the pooling is not a trade
    worth making. Kept free of any `axory` import — recipes must run in an
    isolated venv holding only `PIP_PACKAGES`.
    """
    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if rate != _XVECTOR_SAMPLE_RATE:
        duration = samples.shape[0] / float(rate)
        target_n = int(duration * _XVECTOR_SAMPLE_RATE)
        samples = np.interp(
            np.linspace(0.0, duration, target_n, endpoint=False),
            np.arange(samples.shape[0]) / float(rate),
            samples,
        ).astype("float32")
    return samples


def _speaker_embedding(runtime, voice_id: str):
    """The reference clip's L2-normalised x-vector, shape (1, 512)."""
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "SpeechT5 has no voice of its own: `generate_speech` requires a "
            f"512-d speaker embedding, and voice_id was {voice_id!r}, which is "
            "not a readable reference clip"
        )
    if candidate in runtime.embeddings:
        return runtime.embeddings[candidate]

    import torch

    wave = torch.from_numpy(_load_mono_16k(candidate)).unsqueeze(0)
    with torch.inference_mode():
        # (batch, 1, 512) — the middle axis is speechbrain's segment dimension.
        vector = runtime.encoder.encode_batch(wave.to(runtime.model.device))
    # See the docstring: the scale matters, not just the direction it points in.
    vector = torch.nn.functional.normalize(vector.squeeze(1), dim=-1)
    embedding = vector.to(runtime.model.device)
    runtime.embeddings[candidate] = embedding
    return embedding


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    # SpeechT5's TTS checkpoint is English-only and takes no language argument;
    # keeping the row off other languages is the catalog's job.
    del language

    embedding = _speaker_embedding(runtime, voice_id)
    inputs = runtime.processor(text=text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(runtime.model.device)

    with torch.inference_mode():
        samples = runtime.model.generate_speech(
            input_ids, embedding, vocoder=runtime.vocoder,
            maxlenratio=_MAXLENRATIO,
        )

    samples = samples.detach().float().cpu().numpy().squeeze()
    if samples.size == 0:
        raise RuntimeError("SpeechT5 produced an empty waveform")

    # See `_MAXLENRATIO`. Landing on the cap means the stop token never fired,
    # so the tail is babble and the clip ends mid-word. Rejecting it here gives
    # `_rejected/` a reason that names the cause; letting it through would file
    # a truncated clip under a text it does not finish saying.
    cap_steps = int(input_ids.shape[-1] * _MAXLENRATIO
                    / max(1, int(getattr(runtime.model.config, "reduction_factor", 2))))
    cap_samples = cap_steps * runtime.samples_per_step
    if cap_samples and samples.size >= cap_samples:
        raise RuntimeError(
            f"SpeechT5's decoder ran to its length cap ({samples.size / runtime.sample_rate:.1f}s "
            f"for {input_ids.shape[-1]} input tokens) without emitting a stop "
            "token; the output is truncated mid-utterance"
        )
    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
