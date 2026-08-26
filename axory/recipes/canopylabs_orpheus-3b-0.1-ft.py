"""Orpheus 3B — hand-written recipe.

`config.json` says `LlamaForCausalLM`, so every Auto* class loads this happily
and hands back a text model. That is the trap: the checkpoint really is a Llama,
but the tokens it emits are SNAC audio codes, not words. `AutoModelForCausalLM`
plus `tokenizer.decode` produces a string of `<custom_token_...>` and no audio,
which is why nothing auto-wired even once the gate was lifted — there is no
"does not recognize this architecture" error to catch, just a text model that
answers the wrong question.

NOT THE `orpheus-speech` PACKAGE. PyPI has one (0.1.0, `install_requires=["snac",
"vllm"]`), and it is a streaming wrapper: `AsyncLLMEngine` feeding a background
thread that yields 2048-sample chunks through a `queue.Queue`, decoded with a
28-token sliding window. That shape is built for a socket, not for a dataset —
it re-decodes overlapping windows, drops the head and tail of the utterance, and
pulls an unpinned `vllm` into the environment. This recipe reimplements the same
protocol against `transformers`, which also makes it batchable.

THE PROTOCOL, read off `orpheus_tts/engine_class.py` and `decoder.py`:

  prompt ids = [128259] + tokenizer(f"{voice}: {text}") + [128009, 128260,
                                                           128261, 128257]

  `<custom_token_N>` is vocabulary id `128256 + N` (checked against the
  tokenizer, not assumed), and upstream's
  `int(N) - 10 - ((index % 7) * 4096)` therefore becomes

      code = token_id - 128266 - ((index % 7) * 4096)

  over the running index of *audio* tokens. Seven codes make one frame and fan
  out into SNAC's three levels as 1 / 2 / 4: positions 0 | 1,4 | 2,3,5,6.

DECODED ONCE, NOT IN A SLIDING WINDOW. Upstream decodes `buffer[-28:]` every
seventh token and keeps `audio_hat[:, :, 2048:4096]` of each result, because a
streaming client needs audio before generation finishes. Offline we have the
whole code sequence, so the levels are assembled once and `snac.decode` runs
once over the lot. That is both faster and more correct — the windowed version
never emits the first 27 tokens' audio at all.

DESYNC IS AN ERROR HERE. A token whose id lands outside the 4096-wide window its
position calls for means the model has slipped a frame, and every code after it
decodes at the wrong level. Upstream silently drops such frames; this raises, so
the clip is rejected with a reason instead of being written as noise.

ENGLISH ONLY. The catalog row inherited an eight-language list from the sheet.
`canopylabs/orpheus-3b-0.1-ft` is the English finetune — its card is `language:
- en`, and the multilingual work is a separate research collection of
per-language checkpoints with their own voice names. Asking this checkpoint for
Spanish yields English phonemes under a Spanish label, so anything but English
raises.

REPETITION PENALTY IS NOT OPTIONAL. Upstream: "`repetition_penalty>=1.1` is
required for stable generations." Without it the model loops a frame until the
token budget runs out. 1.1 is the floor rather than the package's 1.3 because
the same sentence notes that raising it makes the model speak faster, and this
row is measured on duration.
"""
# `snac` is the SNAC codec (`hubertsiuzdak/snac_24khz`, ~20 MB). Everything else
# is already in the shared venv, and a plain Llama needs no pinning, so this
# recipe stays out of an isolated environment.
PIP_PACKAGES = [
    "snac",
    "torch",
    "transformers",
    "soundfile",
    "numpy",
]

import hashlib

# `<custom_token_N>` -> id `128256 + N`; audio codes start at N = 10.
_AUDIO_BASE = 128266
_CODEBOOK = 4096
_FRAME = 7

# Verified against the tokenizer at load: 3 opens the human turn, 9 closes it,
# 4/5 close the header, 1 opens audio and 2 ends it.
_PROMPT_PREFIX = (128259,)
_PROMPT_SUFFIX = (128009, 128260, 128261, 128257)
_AUDIO_EOS = 128258
# An unused custom token. Only ever sits behind a zeroed attention mask, so its
# value is irrelevant beyond not colliding with a real one.
_PAD_ID = 128263

# Upstream's English voice list, in its stated order of conversational realism.
_VOICES = ("tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe")

_TEMPERATURE = 0.6
_TOP_P = 0.8
_REPETITION_PENALTY = 1.1
# ~82 audio tokens per second of speech, so this is ~14 s — comfortably past the
# 11 s ceiling the planner enforces, which leaves the duration gate rather than
# the token budget deciding what is too long. A mid-word truncation would be
# rejected anyway, and rejected clips still cost their generation time.
_MAX_NEW_TOKENS = 1200

_SUPPORTED = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, tokenizer, snac, device, rate):
        self.model = model
        self.tokenizer = tokenizer
        self.snac = snac
        self.device = device
        self.rate = rate


def _language(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists; English is both
        # the answer and the only thing this checkpoint can do.
        return "en"
    code = requested.split("-")[0]
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"canopylabs/orpheus-3b-0.1-ft is the English finetune and cannot "
            f"speak {language!r}; the multilingual Orpheus releases are "
            "separate checkpoints"
        )
    return code


def _voice(text: str) -> str:
    """A stable speaker for this line.

    `voice="preset"` means the generator hands every clip `voice_id="default"`,
    so the choice is the recipe's to make. Hashing the text spreads the dataset
    over all eight voices and keeps a resumed run reproducing the same speaker
    for the same line.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return _VOICES[digest[0] % len(_VOICES)]


def load(hf_model_id: str, device: str):
    import torch
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target = device if str(device).startswith("cuda") else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    # Batched generation on a decoder-only model has to pad on the left, or the
    # pad run sits between the prompt and the first generated token.
    tokenizer.padding_side = "left"

    # The control ids above are quoted from upstream. If this checkpoint's
    # tokenizer ever numbered its custom tokens differently, every prompt would
    # still tokenize and every output would still be audio-shaped garbage, so
    # the mapping is checked rather than trusted.
    for offset in (0, 1, 2, 3, 4, 5, 10):
        expected = 128256 + offset
        actual = tokenizer.convert_tokens_to_ids(f"<custom_token_{offset}>")
        if actual != expected:
            raise RuntimeError(
                f"unexpected Orpheus token numbering: <custom_token_{offset}> "
                f"is {actual}, not {expected}"
            )

    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        dtype=torch.bfloat16 if target != "cpu" else torch.float32,
    ).to(target)
    model.eval()
    model.generation_config.pad_token_id = _PAD_ID

    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(target)
    return _Runtime(model, tokenizer, snac, target, 24000)


def _prompt_ids(runtime, text: str, voice: str) -> list:
    body = runtime.tokenizer(f"{voice}: {text}").input_ids
    return list(_PROMPT_PREFIX) + list(body) + list(_PROMPT_SUFFIX)


def _codes_from(generated) -> list:
    """SNAC codes for one clip, from its generated token ids."""
    codes = []
    for token in generated:
        token = int(token)
        if token == _AUDIO_EOS:
            break
        if token < _AUDIO_BASE:
            # Text-side tokens the model can still emit before it commits to
            # audio. They carry no code and must not advance the frame index.
            continue
        position = len(codes) % _FRAME
        code = token - _AUDIO_BASE - (position * _CODEBOOK)
        if not 0 <= code < _CODEBOOK:
            raise RuntimeError(
                f"Orpheus emitted token {token} at frame position {position}, "
                "which is outside that position's codebook — the frame stream "
                "has desynchronised and the rest would decode at the wrong "
                "SNAC level"
            )
        codes.append(code)
    # A partial final frame cannot be decoded; SNAC needs all three levels.
    return codes[: (len(codes) // _FRAME) * _FRAME]


def _decode(runtime, codes: list):
    import torch

    frames = len(codes) // _FRAME
    level0, level1, level2 = [], [], []
    for index in range(frames):
        base = index * _FRAME
        level0.append(codes[base])
        level1.extend((codes[base + 1], codes[base + 4]))
        level2.extend((codes[base + 2], codes[base + 3],
                       codes[base + 5], codes[base + 6]))

    hierarchy = [
        torch.tensor([level0], dtype=torch.int32, device=runtime.device),
        torch.tensor([level1], dtype=torch.int32, device=runtime.device),
        torch.tensor([level2], dtype=torch.int32, device=runtime.device),
    ]
    with torch.inference_mode():
        audio = runtime.snac.decode(hierarchy)
    return audio.squeeze().detach().float().cpu().numpy()


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    import soundfile as sf
    import torch

    for language in languages:
        _language(language)

    prompts = [_prompt_ids(runtime, text, _voice(text)) for text in texts]
    width = max(len(ids) for ids in prompts)
    input_ids, attention = [], []
    for ids in prompts:
        pad = width - len(ids)
        input_ids.append([_PAD_ID] * pad + ids)
        attention.append([0] * pad + [1] * len(ids))

    batch = torch.tensor(input_ids, dtype=torch.long, device=runtime.device)
    mask = torch.tensor(attention, dtype=torch.long, device=runtime.device)

    with torch.inference_mode():
        output = runtime.model.generate(
            input_ids=batch,
            attention_mask=mask,
            do_sample=True,
            temperature=_TEMPERATURE,
            top_p=_TOP_P,
            repetition_penalty=_REPETITION_PENALTY,
            max_new_tokens=_MAX_NEW_TOKENS,
            eos_token_id=_AUDIO_EOS,
            pad_token_id=_PAD_ID,
        )
    # Left padding means the prompt occupies the same width for every row, so
    # the continuation always starts at the same column.
    completions = output[:, batch.shape[1]:].tolist()

    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            codes = _codes_from(completions[index])
            if not codes:
                raise RuntimeError("Orpheus produced no audio tokens for this text")
            samples = _decode(runtime, codes)
            if samples.size == 0:
                raise RuntimeError("SNAC decoded an empty waveform")
            sf.write(out_wav, samples, runtime.rate)
            rates.append(runtime.rate)
        except Exception:
            # One desynced or empty clip costs one clip. `synthesize` is `_run`
            # with a list of one, so the single-clip contract is unchanged.
            rates.append(None)
    if not any(rate for rate in rates):
        raise RuntimeError("Orpheus wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [voice_id], [language])[0]
    if rate is None:
        raise RuntimeError("Orpheus produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(
        runtime, list(texts), list(out_wavs), list(voice_ids), list(languages),
    )


# Eight voices, a 3B Llama in bf16 (~6.5 GB) and a 20 MB codec. The ladder can
# climb both axes; 16 is where the KV cache for 1200-token continuations starts
# competing with a second instance on the same card.
MAX_BATCH = 16
