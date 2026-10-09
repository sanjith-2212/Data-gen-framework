"""rumik-oss-1 — hand-written recipe.

A 3B Indic TTS (Tiny Aya / Cohere2 backbone) that emits flattened Mimi codec
tokens: eight codebook tokens per 12.5 Hz frame, i.e. 100 tokens per second of
audio, decoded by the Mimi codec bundled under `codec/`. Loaded with
`trust_remote_code` from the repo's own `modeling_rumik_oss.py`; the main venv's
transformers (5.x) satisfies its `transformers>=4.57,<6`, so no isolated env.

VOICES. Four released speakers — Ira, Aisha, Siya, Zoya — each documented as
speaking all 22 languages equally well. The prompt also carries a description
(tone, accent, pace); that is chosen deterministically from (speaker, text) so
the same clip is regenerated identically on resume, with "professional" and
"steady" weighted up because the corpus is read prose, not drama.

BATCHING. The repo's `generate_audio` is written for one sequence: it stops only
when *every* row's stop head fires, and it takes positions from the cache, so a
left-padded batch would be shifted. `_generate_batch` is the same algorithm —
stop predictor over the last hidden state, sampling restricted to the audio
vocabulary, temperature 0.8 / top-k 30 as the card's showcase — with per-row
stopping and explicit position ids, so a padded batch is equivalent to running
each row alone.
"""
PIP_PACKAGES = ["accelerate", "soundfile"]

import hashlib

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000
MAX_BATCH = 32

HINDI_VOICES = ["Ira", "Aisha", "Siya", "Zoya"]

_TONES = ("professional", "professional", "happy", "excited", "sad", "angry")
_PACES = ("steady", "steady", "slow", "fast")

# 100 tokens per second of audio; clips are capped at ~11 s of text, and the
# stop head ends generation long before this in normal operation.
_MAX_NEW_TOKENS = 1800
_MIN_NEW_TOKENS = 8
_TEMPERATURE = 0.8
_TOP_K = 30

_UNSPECIFIED = {"", "auto", "default", "und", "unknown"}


class _Runtime:
    def __init__(self, model, tokenizer, mimi, device):
        self.model = model
        self.tokenizer = tokenizer
        self.mimi = mimi
        self.device = device


def load(hf_model_id: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id, trust_remote_code=True,
        dtype=torch.bfloat16 if target == "cuda" else torch.float32,
    ).eval().to(target)
    mimi = MimiModel.from_pretrained(hf_model_id, subfolder="codec").eval().to(target)
    return _Runtime(model, tokenizer, mimi, target)


def _voice(voice_id) -> str:
    name = str(voice_id or "").strip()
    for candidate in HINDI_VOICES:
        if name.lower() == candidate.lower():
            return candidate
    return HINDI_VOICES[0]


def _check_language(language: str) -> None:
    requested = (language or "").strip().lower()
    if requested not in _UNSPECIFIED and requested[:2] != "hi":
        raise RuntimeError(f"this rumik-oss-1 recipe serves Hindi only, asked for {language!r}")


def _prompt(voice: str, text: str) -> str:
    digest = hashlib.sha256(f"{voice}\x00{text}".encode("utf-8")).digest()
    tone = _TONES[digest[0] % len(_TONES)]
    pace = _PACES[digest[1] % len(_PACES)]
    description = f"{tone}, Hindi accent, {pace} pace"
    # [BOS] <text> Speaker: <description="..."> text <audio> — BOS is added by
    # the tokenizer itself.
    return f'<text>{voice}: <description="{description}"> {" ".join(text.split())}<audio>'


def _generate_batch(runtime, prompts, seed: int):
    import torch

    model = runtime.model
    config = model.config
    tok = runtime.tokenizer(prompts, return_tensors="pt", padding=True).to(runtime.device)
    input_ids, mask = tok.input_ids, tok.attention_mask
    batch = input_ids.shape[0]
    positions = (mask.long().cumsum(-1) - 1).clamp(min=0)

    allowed = model.audio_token_ids(device=input_ids.device)
    end_id = int(config.audio_end_token_id)
    generator = torch.Generator(device=input_ids.device).manual_seed(seed)

    with torch.inference_mode():
        out = model(
            input_ids=input_ids, attention_mask=mask, position_ids=positions,
            use_cache=True, output_hidden_states=True, return_dict=True,
        )
        cache = out.past_key_values
        scores = out.logits[:, -1, :].float()
        hidden = out.hidden_states[-1][:, -1:, :]
        next_pos = positions[:, -1:] + 1

        done = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
        emitted: list[list[int]] = [[] for _ in range(batch)]
        neg = torch.finfo(scores.dtype).min
        for step in range(_MAX_NEW_TOKENS):
            if step >= _MIN_NEW_TOKENS:
                stop = torch.sigmoid(model.stop_predictor(hidden).squeeze(-1)).squeeze(-1)
                done |= stop.float() > 0.5
            if bool(done.all()):
                break
            restricted = torch.full_like(scores, neg)
            restricted.index_copy_(1, allowed, scores.index_select(1, allowed))
            if step < _MIN_NEW_TOKENS:
                restricted[:, end_id] = neg
            restricted = restricted / _TEMPERATURE
            k = min(_TOP_K, restricted.shape[-1])
            cutoff = torch.topk(restricted, k, dim=-1).values[:, -1:]
            restricted = restricted.masked_fill(restricted < cutoff, neg)
            probs = torch.softmax(restricted, dim=-1)
            token = torch.multinomial(probs, 1, generator=generator)
            token = torch.where(done[:, None], torch.full_like(token, end_id), token)
            # One device->host copy per step rather than one per row.
            values = token.squeeze(1).tolist()
            active = (~done).tolist()
            for row, (value, live) in enumerate(zip(values, active)):
                if not live:
                    continue
                if value == end_id:
                    done[row] = True
                else:
                    emitted[row].append(value)
            if bool(done.all()):
                break
            mask = torch.cat((mask, torch.ones_like(token)), dim=1)
            out = model(
                input_ids=token, attention_mask=mask, position_ids=next_pos,
                past_key_values=cache, use_cache=True, output_hidden_states=True,
                return_dict=True,
            )
            next_pos = next_pos + 1
            cache = out.past_key_values
            scores = out.logits[:, -1, :].float()
            hidden = out.hidden_states[-1][:, -1:, :]
    return emitted


def _decode(runtime, tokens) -> np.ndarray:
    import torch

    codes = runtime.model.audio_tokens_to_codes(tokens)
    with torch.inference_mode():
        wav = runtime.mimi.decode(codes.to(runtime.device)).audio_values[0, 0]
    return wav.float().cpu().numpy().astype("float32")


def _run(runtime, texts, voices, out_wavs) -> list:
    prompts = [_prompt(v, t) for v, t in zip(voices, texts)]
    digest = hashlib.sha256("\x00".join(prompts).encode("utf-8")).digest()
    emitted = _generate_batch(runtime, prompts, int.from_bytes(digest[:8], "big") % (2**63))
    rates = []
    for tokens, out_wav in zip(emitted, out_wavs):
        try:
            samples = _decode(runtime, tokens)
            if samples.size < SAMPLE_RATE // 4:
                raise RuntimeError("too short")
            sf.write(out_wav, samples, SAMPLE_RATE)
            rates.append(SAMPLE_RATE)
        except Exception:
            rates.append(None)
    if not any(rates):
        raise RuntimeError("rumik-oss-1 wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    _check_language(language)
    rate = _run(runtime, [text], [_voice(voice_id)], [out_wav])[0]
    if rate is None:
        raise RuntimeError("rumik-oss-1 produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    for language in languages:
        _check_language(language)
    return _run(runtime, list(texts), [_voice(v) for v in voice_ids], list(out_wavs))
