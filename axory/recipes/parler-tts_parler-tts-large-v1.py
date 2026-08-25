"""Parler-TTS Large v1 — hand-written recipe.

The checkpoint's `config.json` says `model_type: parler_tts`, which no released
`transformers` knows: the pipeline and the Auto* classes both stop at
"Transformers does not recognize this architecture", and with the recipe-writing
tier switched off that was the whole resolution ladder. The architecture lives
in Hugging Face's separate `parler-tts` package, so it has to be installed and
imported by name.

ISOLATED ENV, NOT THE SHARED ONE. `parler-tts` pins `transformers<=4.46.1` and
its `ParlerTTSDecoder` calls into the pre-4.47 cache API — `DynamicCache` gained
its current `update`/`get_seq_length` contract after that, and the main venv is
on a much later release for the sake of every other model in the catalog.
Installing the pin there would break them; installing it here costs one venv.

VOICE. Parler has no speaker embedding and no reference audio: the voice is
described in English prose in a second prompt, and the checkpoint was fine-tuned
so that 34 first names map to consistent voices. `voice_id` is therefore always
"default" for this row — the planner only fills it in for `voice="clone"` — and
the recipe picks the speaker itself, deterministically from the text, so a
resume respeaks nothing in a different voice and the dataset gets 34 speakers
instead of one. The names are the ones upstream's model card lists as the
consistent set; anything outside it drifts between generations.

ENGLISH ONLY. v1 is trained on English speech and the description prompt is
parsed as English. Handing it another language produces fluent-sounding English
phonetics wrapped around foreign graphemes, which is worse than a failure
because it lands in the dataset labelled as that language.
"""
PIP_PACKAGES = [
    "git+https://github.com/huggingface/parler-tts.git",
    "torch",
    "soundfile",
    "numpy<2",
]

# See the docstring: the transformers pin is incompatible with the shared venv.
ISOLATED_ENV = True

import hashlib

import numpy as np
import soundfile as sf

# Ceiling for `synthesize_batch`, and the top of the smoke ladder. Parler-Large
# is a 2.2B encoder-decoder whose decoder runs to `_MAX_NEW_TOKENS` for the
# longest item in the batch, and each sequence carries its own description
# prompt through the cross-attention cache as well. 16 is where a batch of
# eleven-second clips still fits beside another instance on the same card.
MAX_BATCH = 16

# 86 tokens per second of audio at Parler's DAC frame rate, and the pipeline
# caps a clip at 11 s; the slack covers the description prefix and the stop
# token. Left generous because an early stop is free and a truncated clip is a
# rejected clip.
_MAX_NEW_TOKENS = 1200

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# The names upstream documents as reproducing a consistent voice. Ordered, not
# a set, because the index is derived from a hash and must not move between
# runs.
_SPEAKERS = (
    "Laura", "Gary", "Jon", "Lea", "Karen", "Rick", "Brenda", "David",
    "Eileen", "Jordan", "Mike", "Yann", "Joy", "James", "Eric", "Lauren",
    "Rose", "Will", "Jason", "Aaron", "Naomie", "Alisa", "Patrick", "Jerry",
    "Tina", "Jenna", "Bill", "Tom", "Carol", "Barbara", "Rebecca", "Anna",
    "Bruce", "Emily",
)

# Two recording conditions rather than one, for a little acoustic variety, both
# phrased the way the fine-tuning captions were. "very close recording" and
# "almost no background noise" are the two phrases the card singles out as the
# levers for high-quality output, so both variants keep them.
_CONDITIONS = (
    "in a very close recording that almost has no background noise",
    "in a very close-sounding recording with almost no background noise",
)

_PACES = ("slightly slowly", "at a moderate speed", "slightly quickly")


class _Runtime:
    def __init__(self, model, tokenizer, description_tokenizer, device, rate):
        self.model = model
        self.tokenizer = tokenizer
        # v1 uses one tokenizer for both prompts, but upstream's examples keep
        # them as separate handles because the mini checkpoints do not. Keeping
        # the same shape here means a checkpoint swap is a one-line change.
        self.description_tokenizer = description_tokenizer
        self.device = device
        self.rate = rate


def _check_language(language: str) -> None:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        return
    if requested[:2] != _PROBE_LANGUAGE:
        raise RuntimeError(
            f"Parler-TTS Large v1 is English-only and was asked for {language!r}"
        )


def _description(text: str) -> str:
    """A caption describing the voice, chosen deterministically from the text.

    Hashed rather than counted so that two models reading the same corpus in a
    different order do not end up in lockstep on the same speaker, and so a
    resume that replays part of a slice picks the voice it picked before.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    speaker = _SPEAKERS[digest[0] % len(_SPEAKERS)]
    pace = _PACES[digest[1] % len(_PACES)]
    condition = _CONDITIONS[digest[2] % len(_CONDITIONS)]
    return (
        f"{speaker} delivers the words {pace} and with a clear, expressive "
        f"voice, {condition}."
    )


def load(hf_model_id: str, device: str):
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    dtype = torch.float16 if target == "cuda" else torch.float32
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        hf_model_id, torch_dtype=dtype,
    ).to(target).eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    if tokenizer.pad_token_id is None:
        # Needed to pad a batch at all; the attention mask keeps the padding out
        # of the forward pass, so reusing EOS is safe.
        tokenizer.pad_token = tokenizer.eos_token
    return _Runtime(
        model, tokenizer, tokenizer, target,
        int(model.config.sampling_rate),
    )


def _write(runtime, waveform, out_wav: str) -> int:
    samples = np.asarray(waveform.detach().float().cpu().numpy(), dtype="float32")
    samples = samples.squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("Parler-TTS produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate


def _run(runtime, texts, out_wavs) -> list:
    import torch

    descriptions = [_description(text) for text in texts]
    # Right padding for both, and no left-padding subtlety to worry about: this
    # is an encoder-decoder, so the prompts are consumed by cross-attention
    # through a mask rather than continued from, and the decoder starts from its
    # own BOS at index zero for every item in the batch.
    described = runtime.description_tokenizer(
        descriptions, return_tensors="pt", padding=True,
    ).to(runtime.device)
    prompted = runtime.tokenizer(
        texts, return_tensors="pt", padding=True,
    ).to(runtime.device)

    # One sampler for the whole batch, so the seed comes from all of its texts
    # together: still deterministic across resumes and retries, but determined
    # by the batch a clip landed in rather than by the clip alone. Identical to
    # the per-text seed when the batch holds one item, which is the path a
    # single-clip retry takes.
    digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).digest()
    torch.manual_seed(int.from_bytes(digest[:8], "big"))

    with torch.inference_mode():
        generation = runtime.model.generate(
            input_ids=described.input_ids,
            attention_mask=described.attention_mask,
            prompt_input_ids=prompted.input_ids,
            prompt_attention_mask=prompted.attention_mask,
            max_new_tokens=_MAX_NEW_TOKENS,
            do_sample=True,
        )

    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            rates.append(_write(runtime, generation[index], out_wav))
        except Exception:
            # One bad clip costs one clip. Raising here would fail the whole
            # call and, since `synthesize` is `_run` with a list of one, the
            # single-clip contract is unchanged.
            rates.append(None)
    if not any(rate for rate in rates):
        raise RuntimeError("Parler-TTS wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    _check_language(language)
    rate = _run(runtime, [text], [out_wav])[0]
    if rate is None:
        raise RuntimeError("Parler-TTS produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    for language in languages:
        _check_language(language)
    return _run(runtime, list(texts), list(out_wavs))
