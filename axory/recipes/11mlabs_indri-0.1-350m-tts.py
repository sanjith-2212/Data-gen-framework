"""Indri 0.1 (11mlabs) — hand-written recipe, for both the 350M and 124M models.

A GPT-2 (24 layers at 1024 for 350m, 12 at 768 for 124m) trained on English and
Hindi speech, emitting Kyutai Mimi codes: 8 codebooks of 2048, interleaved one
token per codebook, offset into the vocabulary at 50257. Mimi runs at 12.5 Hz, so
speech costs 100 tokens per second.

PROTOCOL, read off the repo's own `tts_pipeline.py` (identical in both repos):

    [text] tok(sanitised text) [convert] [mimi] [spkr_NN]   -> audio tokens ... [stop]

where the text is lowercased with whitespace and repeated punctuation collapsed,
and an `AlternatingCodebooksLogitsProcessor` masks every logit outside the
codebook the current position belongs to (plus `[stop]`). Generation config:
T=0.5, top_k=15. Codes are de-interleaved per codebook and shifted down by
2048 x codebook index before `MimiModel.decode`.

The upstream pipeline is not used because its batching is unfinished (its own
`_prepare_mimi_batch` references undefined names) and it stacks per-item codes
with `vstack`, which fails for clips of different length. This reimplements the
same steps with a left-padded batched `generate` and decodes each clip on its
own.

CONTEXT CEILING. GPT-2's 1024 positions include the prompt, so the longest clip
is about (1024 - prompt) / 100 ≈ 9 s. A line that runs out of positions before
`[stop]` is truncated mid-word; that item is reported as failed rather than
written, because a truncated clip would carry a transcript it does not speak.

SPEAKERS. 78 `[spkr_N]` tokens exist; the card documents 13, of which nine are
Indian (`🇮🇳`): 68, 69 (book readers), 70 (motivational speaker), 62 (book reader,
heavy), 53 (recipe reciter, female), 60 (book reader, female), 75
(entrepreneur), 77 (influencer), 66 (politician). Which of them keep a stable,
distinct identity on Hindi text was measured; see HINDI_VOICES.
"""
PIP_PACKAGES = ["torch", "transformers", "soundfile", "numpy"]

import re

_NUM_CODEBOOKS = 8
_CODEBOOK = 2048
_AUDIO_OFFSET = 50257
_MAX_POSITIONS = 1024
_SAMPLE_RATE = 24000
_TEMPERATURE = 0.5
_TOP_K = 15

HINDI_VOICES = [
    "[spkr_68]", "[spkr_69]", "[spkr_70]", "[spkr_62]", "[spkr_53]",
    "[spkr_60]", "[spkr_75]", "[spkr_77]", "[spkr_66]",
]


def _sanitize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"([,\.?])+", r"\1", text)
    return text.strip()


class _Runtime:
    def __init__(self, repo: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

        self.device = device if str(device).startswith("cuda") else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        # bf16 measured 2.9x faster than fp32 at batch 64 (20.5x vs 7.1x
        # realtime on the 350M) with unchanged Whisper CER (median 0.07).
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
        ).to(self.device).eval()
        self.mimi = MimiModel.from_pretrained("kyutai/mimi").to(self.device).eval()

        def single(token: str) -> int:
            ids = self.tokenizer.encode(token)
            if len(ids) != 1:
                raise RuntimeError(f"indri token {token!r} is not a single id: {ids}")
            return ids[0]

        self.text_mod = single("[text]")
        self.convert = single("[convert]")
        self.mimi_mod = single("[mimi]")
        self.stop = single("[stop]")
        self.speakers = {name: single(name) for name in HINDI_VOICES}

    def prompt(self, text: str, speaker: str) -> list:
        return ([self.text_mod] + self.tokenizer.encode(_sanitize(text))
                + [self.convert, self.mimi_mod, self.speakers[speaker]])


def _codebook_processor(start: int, stop: int):
    from transformers import LogitsProcessor

    class _Alternating(LogitsProcessor):
        def __call__(self, input_ids, scores):
            index = (input_ids.shape[-1] - start) % _NUM_CODEBOOKS
            low = _AUDIO_OFFSET + index * _CODEBOOK
            out = scores.clone()
            out[:, :low] = -float("inf")
            out[:, low + _CODEBOOK:] = -float("inf")
            out[:, stop] = scores[:, stop]
            return out

    return _Alternating()


def load(hf_model_id: str, device: str):
    return _Runtime(hf_model_id, device)


def _check_language(language: str) -> None:
    code = (language or "").strip().lower().split("-")[0]
    if code not in {"", "auto", "default", "hi", "en"}:
        raise RuntimeError(f"Indri speaks Hindi and English, not {language!r}")


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    import soundfile as sf
    import torch
    from transformers import LogitsProcessorList

    from axory.recipe_support.snac_lm import pick_voice

    for language in languages:
        _check_language(language)
    prompts = [runtime.prompt(t, pick_voice(v, HINDI_VOICES, t))
               for t, v in zip(texts, voice_ids)]
    width = max(len(p) for p in prompts)
    if width >= _MAX_POSITIONS - 100:
        raise RuntimeError("text too long for Indri's 1024-position context")
    ids = [[runtime.stop] * (width - len(p)) + p for p in prompts]
    mask = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    batch = torch.tensor(ids, device=runtime.device)
    attention = torch.tensor(mask, device=runtime.device)
    with torch.inference_mode():
        out = runtime.model.generate(
            input_ids=batch, attention_mask=attention, do_sample=True,
            temperature=_TEMPERATURE, top_k=_TOP_K,
            max_new_tokens=_MAX_POSITIONS - width,
            eos_token_id=runtime.stop, pad_token_id=runtime.stop,
            logits_processor=LogitsProcessorList([_codebook_processor(width, runtime.stop)]),
        )
    rates = []
    for row, out_wav in zip(out[:, width:].tolist(), out_wavs):
        try:
            if runtime.stop not in row:
                raise RuntimeError("ran out of context before [stop]; clip would be truncated")
            tokens = row[: row.index(runtime.stop)]
            frames = len(tokens) // _NUM_CODEBOOKS
            if frames < 6:
                raise RuntimeError("Indri produced (almost) no audio tokens")
            codes = torch.tensor(tokens[: frames * _NUM_CODEBOOKS], device=runtime.device)
            codes = (codes - _AUDIO_OFFSET).view(frames, _NUM_CODEBOOKS).T
            codes = codes - torch.arange(_NUM_CODEBOOKS, device=runtime.device)[:, None] * _CODEBOOK
            if codes.min() < 0 or codes.max() >= _CODEBOOK:
                raise RuntimeError("audio token outside its codebook")
            with torch.inference_mode():
                audio = runtime.mimi.decode(codes.unsqueeze(0)).audio_values
            sf.write(out_wav, audio.squeeze().float().cpu().numpy(), _SAMPLE_RATE)
            rates.append(_SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 — one bad item costs one clip
            print(f"  [indri] item failed: {type(exc).__name__}: {exc}")
            rates.append(None)
    if not any(rates):
        raise RuntimeError("Indri wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id],
                            languages=[language])[0]
    if rate is None:
        raise RuntimeError("Indri produced no audio for this text")
    return rate


# The card quotes ~300 sequences at full context on a 48 GB card for the 350M
# model; 64 leaves room for several instances.
MAX_BATCH = 64
