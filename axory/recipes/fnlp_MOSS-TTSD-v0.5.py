"""MOSS-TTSD v0.5 — hand-written recipe.

Four workbook rows ride on this one checkpoint — MOSS-TTS Delay, Nano, Local and
the VoiceGenerator family — which between them are 207 of the run's 3,400 hours,
more than any other model. It is worth getting right.

WHY THIS RUNS IN ITS OWN ENVIRONMENT. The repo's remote code was written against
transformers 4.53 — its own `config.json` says so — and it does not merely use
that version's public API, it subclasses its generation internals:
`MossTTSDGenerationMixin._sample` is a fork of 4.53's, calling
`self._get_initial_cache_position`, `self._tie_or_clone_weights` and friends. The
shared venv is on 5.x for vLLM, and on 5.x every one of those is gone or moved.

That was established the expensive way, by fixing them one at a time in the
shared venv: the codec's type check, the `inited` buffer shapes, the missing
`config.pad_token_id`, `_tied_weights_keys` as a list, the `tie_weights`
signature, the `common_kwargs` bucket, the conversation-less chat template, the
`_sample` signature. Eight shims in, generation still had not started, and each
one was a private API that could move again. A version pin is one decision that
covers all of them, and `ISOLATED_ENV` is what it exists for.

Three more things are specific enough to need writing down.

*   The processor needs a second repo. `AutoProcessor.from_pretrained` takes a
    `codec_path` pointing at `fnlp/XY_Tokenizer_TTSD_V0_hf`, the neural codec
    that turns generated tokens back into audio. Omit it and the processor
    builds without an audio tokenizer and `batch_decode` returns text only.

*   The codec's `inited` flags decide whether its vector quantizers re-run
    k-means, and getting them wrong destroys the codebook silently. See
    `_verify_codebook_flags`.

*   It is a *dialogue* model. Input is a script tagged `[S1]`/`[S2]`, which the
    processor rewrites to `<speaker1>`/`<speaker2>`; text with no tag at all
    produces an empty turn. We want single-speaker clips of about five seconds,
    so everything is emitted as one `[S1]` turn — this is a two-speaker
    podcast model being used for monologue, which it handles, but it is not
    what its authors were aiming at.

Cloning follows the same prompt-continuation rule as Dia and F5-TTS: the
processor concatenates `prompt_text + text` and hands the model
`prompt_audio` alongside, so the prompt's transcript is what tells it where the
audio it was given stops. `axory.refspeakers` writes that transcript into a
`.txt` sidecar beside each downloaded clip, and the catalog marks all four rows
`needs_ref_text=True` so only clips that have one are ever chosen. A clip
without a sidecar is used as no clip at all, which yields an invented voice
rather than a truncated one.

`processor.batch_decode` returns `(texts, audios)` where `audios[i]` is a *list*
of fragments — the model may split a long script — at 24 kHz. For a single short
turn there is normally one, but they are concatenated rather than indexed, since
taking `[0]` would silently drop the back half of any clip that did split.

BATCHING. The processor already takes a *list* of items and the decode is already
`batch_decode`, so the batch path is the natural one here and the single-clip
path is the special case — both go through `_run`. This matters more for this
model than for any other in the catalog: it is 207 of the 3,400 hours, and it is
autoregressive, so at batch 1 the GPU spends most of each step waiting on one
token's worth of work. The cost is padding waste, which is why `MAX_BATCH` is
bounded rather than open-ended: the shared `max_new_tokens` is the longest
utterance in the batch, and every shorter one keeps generating until the whole
batch stops.
"""
# `transformers` is pinned to the version the remote code forks; see the
# docstring. `einops` is what the codec's `rearrange` calls come from and it is
# not a transformers dependency, so it has to be named here. torch and
# torchaudio are unpinned: `tts_env` replaces the env's torch when it turns out
# to have no kernels for this host's GPUs, and pinning would fight that.
PIP_PACKAGES = [
    "transformers==4.53.2",
    "torch",
    "torchaudio",
    "einops",
    "soundfile",
    "numpy",
    "accelerate",
]

# The pin above is the whole point: it cannot go in the shared venv, which is on
# transformers 5.x for vLLM and refuses protected-package downgrades anyway.
ISOLATED_ENV = True

# Ceiling the smoke ladder is allowed to climb to for this model. Measured on
# one instance with the twelve-word probe sentence: RTF 5.7 at batch 1, 15.2 at
# 4, 40.6 at 16, 45.7 at 32, 50.6 at 48. The curve is still rising at 48, but
# every one of those clips was the same length; real corpus text is not, and the
# padding waste that flat measurement hides grows with the batch. 32 is where
# the measured gain (13% over 16) already sits below the ladder's threshold.
MAX_BATCH = 32


import os

import soundfile as sf

# The codec that decodes generated tokens to waveform. Named separately from the
# model repo and not discoverable from it; see the docstring.
_CODEC_REPO = "fnlp/XY_Tokenizer_TTSD_V0_hf"

# The codec's output rate, per the model card's `torchaudio.save(..., 24000)`.
_SAMPLE_RATE = 24000

# Generation budget. The model is trained for up to 960 seconds of dialogue and
# will happily wander there; our clips are meant to average five seconds, so the
# cap is sized off the text and bounded hard. Units are LM tokens, not frames,
# so the ratio is empirical rather than derived.
_TOKENS_PER_WORD = 26
_MIN_NEW_TOKENS = 256
_MAX_NEW_TOKENS = 1600

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, processor, model):
        self.processor = processor
        self.model = model
        self.sample_rate = _SAMPLE_RATE


def _verify_codebook_flags(codec) -> None:
    """Fail loudly if the codec's quantizers think they are uninitialised.

    `VectorQuantize` registers `inited` as `tensor(not kmeans_init)` with
    `kmeans_init=True`, so a freshly built quantizer says False; the checkpoint
    says True for all eight. `VectorQuantize.forward` reads it:

        if self.kmeans_init and not self.inited.item(): self.init_codebook(...)

    and `init_codebook` runs k-means over whatever it was handed and `copy_`s the
    result over the trained codebook. The encode path is only reached when a
    prompt clip is passed, so a worker that loaded these flags wrongly would
    quietly replace the codec's codebook with eight clusters fitted to one
    five-second reference on its first *cloning* call, and decode every clip
    after that through the wreckage. Nothing raises; the audio turns to noise.

    Under the pinned transformers the flags load correctly — the stored shape is
    `(1,)` against a `()` buffer and the copy broadcasts — so this is a check
    rather than a repair. It stays because the failure it guards against is
    invisible in the output and would be attributed to the model.
    """
    flags = [(name, buffer) for name, buffer in codec.named_buffers()
             if name.endswith(".inited")]
    if not flags:
        raise RuntimeError(
            "XY-Tokenizer exposed no `inited` buffers; the codec's quantizer "
            "layout has changed and _verify_codebook_flags needs revisiting"
        )
    uninitialised = [name for name, buffer in flags if not bool(buffer.reshape(-1)[0])]
    if uninitialised:
        raise RuntimeError(
            "XY-Tokenizer loaded with uninitialised quantizers "
            f"({', '.join(uninitialised)}); encoding a prompt clip would "
            "overwrite the trained codebook with k-means over that clip"
        )


def load(hf_model_id: str, device: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    # This host SIGFPEs in CPU convolutions with 128+ channels, which is exactly
    # the shape of the codec decoder. It runs on GPU here, but a probe or a
    # CPU-only fallback would land straight in it.
    torch.backends.mkldnn.enabled = False

    processor = AutoProcessor.from_pretrained(
        hf_model_id, codec_path=_CODEC_REPO, trust_remote_code=True,
    )
    _verify_codebook_flags(processor.audio_tokenizer)

    on_gpu = str(device).startswith("cuda")
    model = AutoModel.from_pretrained(
        hf_model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if on_gpu else torch.float32,
    )
    # Not `device_map="auto"`, which the card uses: the pool pins each worker to
    # one GPU and accelerate would happily shard across both, so two workers on
    # the same card would each hold half of the other's model.
    target = device if on_gpu else "cpu"
    model = model.to(target).eval()
    # The codec is a second model hanging off the processor and `from_pretrained`
    # never moves it, exactly as with Dia's DAC. Left on the CPU it is both the
    # slowest part of a call and the one that faults; see the mkldnn note above.
    processor.audio_tokenizer.to(target).eval()
    return _Runtime(processor, model)


def _reference(voice_id: str):
    """(clip path, transcript), or (None, "") when this call is not a clone.

    Both or neither — audio without its text is what makes a prompt-continuation
    model truncate. No `axory` import: recipes must run in isolated virtualenvs.
    """
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None, ""
    if not os.path.isfile(candidate):
        return None, ""
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            transcript = handle.read().strip()
    except OSError:
        return None, ""
    return (candidate, transcript) if transcript else (None, "")


def _tagged(line: str) -> str:
    stripped = (line or "").strip()
    return stripped if stripped.startswith("[S") else f"[S1] {stripped}"


def _token_budget(text: str) -> int:
    estimate = max(len(text.split()), 1) * _TOKENS_PER_WORD
    return max(_MIN_NEW_TOKENS, min(_MAX_NEW_TOKENS, estimate))


def _item(text: str, voice_id: str) -> dict:
    reference, transcript = _reference(voice_id)
    item = {"text": _tagged(text)}
    if reference is not None:
        item["prompt_audio"] = reference
        item["prompt_text"] = _tagged(transcript)
    return item


def _run(runtime, texts, out_wavs, voice_ids) -> list:
    """Generate the whole list in one pass and write whatever came back.

    A clip that produced nothing is left without a file rather than failing the
    others: the caller reads the directory, so one silent item out of sixteen
    costs one clip, not the batch. Only a pass in which *nothing* was written
    raises, which is what keeps the single-clip contract intact — `synthesize`
    is this function with a list of one, and it must still throw.
    """
    import numpy as np
    import torch

    items = [_item(text, voice) for text, voice in zip(texts, voice_ids)]
    inputs = runtime.processor(items)
    device = runtime.model.device
    # One budget for the batch, so it is the longest utterance's: a shorter one
    # would truncate every clip above it.
    budget = max(_token_budget(text) for text in texts)
    with torch.inference_mode():
        token_ids = runtime.model.generate(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
            max_new_tokens=budget,
        )

    _texts, audios = runtime.processor.batch_decode(token_ids)
    written = 0
    first_error = ""
    rates = []
    for index, out_wav in enumerate(out_wavs):
        fragments = audios[index] if audios and index < len(audios) else None
        if not fragments:
            first_error = first_error or "MOSS-TTSD returned no audio"
            rates.append(None)
            continue
        # Concatenated, not `[0]`: a script the model chose to split would
        # otherwise lose everything after the first fragment.
        samples = np.concatenate([
            np.asarray(fragment.detach().float().cpu().numpy(),
                       dtype="float32").squeeze()
            for fragment in fragments
        ])
        if samples.size == 0:
            first_error = first_error or "MOSS-TTSD produced an empty waveform"
            rates.append(None)
            continue
        sf.write(out_wav, samples, _SAMPLE_RATE)
        written += 1
        rates.append(_SAMPLE_RATE)

    if written == 0:
        raise RuntimeError(first_error or "MOSS-TTSD returned no audio")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    # No language argument exists: MOSS-TTSD is bilingual zh/en and infers which
    # from the characters. The catalog keeps it off everything else.
    del language
    return _run(runtime, [text], [out_wav], [voice_id])[0]


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    del languages
    voices = list(voice_ids or ["default"] * len(texts))
    return _run(runtime, list(texts), list(out_wavs), voices)
