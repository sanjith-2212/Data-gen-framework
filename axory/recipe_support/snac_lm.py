"""Batched generation for Llama + SNAC-24kHz speech models (the Orpheus family).

Svara-TTS, Veena and snorTTS-Indic are all finetunes of Canopy's Orpheus
recipe: a Llama-3.2-3B whose vocabulary is extended by 7 x 4096 audio tokens
starting at id 128266, emitting seven tokens per SNAC frame. They differ only in
the prompt — speaker tag syntax, which control tokens wrap the human turn — and
in recommended sampling. Everything after the prompt is identical and lives
here, so each recipe is just its prompt format and its voice list.

The decoding conventions are the ones `canopylabs_orpheus-3b-0.1-ft.py`
documents at length and are not repeated here: codes are taken from audio
tokens only, positions 0 | 1,4 | 2,3,5,6 fan out into SNAC's three levels, the
whole sequence is decoded once rather than in a streaming window, and a token
outside its position's codebook raises instead of being dropped (a desynced
frame stream decodes as noise, which the validator cannot tell from speech).

Batching is a left-padded `generate` over prompts that share a checkpoint. The
pad id is an unused custom token behind a zero attention mask.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

AUDIO_BASE = 128266
CODEBOOK = 4096
FRAME = 7
END_OF_SPEECH = 128258
END_OF_AI = 128262
PAD_ID = 128263
SAMPLE_RATE = 24000

# ~82 audio tokens per second of speech; 1200 is ~14.6 s, past the 11 s clip
# ceiling, so the duration gate rather than truncation decides what is too long.
DEFAULT_MAX_NEW_TOKENS = 1200


class SnacLM:
    """One Llama checkpoint plus the SNAC decoder, on one device."""

    def __init__(self, repo: str, device: str, *, eos_ids: Sequence[int] = (END_OF_SPEECH,),
                 pad_id: int = PAD_ID, tokenizer_repo: str = "") -> None:
        import torch
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device if str(device).startswith("cuda") else "cpu"
        self.repo = repo
        self.eos_ids = list(eos_ids)
        self.pad_id = pad_id
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_repo or repo)
        model = AutoModelForCausalLM.from_pretrained(
            repo, dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
        ).to(self.device)
        model.eval()
        model.generation_config.pad_token_id = pad_id
        self.model = model
        self.snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(self.device)
        self._check_numbering()

    def _check_numbering(self) -> None:
        """`<custom_token_N>` must be id 128256 + N, or every prompt is wrong."""
        for offset in (1, 2, 3, 4, 5, 10):
            actual = self.tokenizer.convert_tokens_to_ids(f"<custom_token_{offset}>")
            if actual != 128256 + offset:
                raise RuntimeError(
                    f"unexpected token numbering in {self.repo}: <custom_token_{offset}> "
                    f"is {actual}, not {128256 + offset}"
                )

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False).input_ids)

    # -- generation --------------------------------------------------------

    def generate(self, prompts: Sequence[Sequence[int]], *, temperature: float,
                 top_p: float, repetition_penalty: float,
                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                 seed: Optional[int] = None) -> list[list[int]]:
        import torch

        width = max(len(p) for p in prompts)
        ids, mask = [], []
        for prompt in prompts:
            pad = width - len(prompt)
            ids.append([self.pad_id] * pad + list(prompt))
            mask.append([0] * pad + [1] * len(prompt))
        batch = torch.tensor(ids, dtype=torch.long, device=self.device)
        attention = torch.tensor(mask, dtype=torch.long, device=self.device)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=batch, attention_mask=attention, do_sample=True,
                temperature=temperature, top_p=top_p,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens, eos_token_id=self.eos_ids,
                pad_token_id=self.pad_id,
            )
        return out[:, batch.shape[1]:].tolist()

    # -- decoding ------------------------------------------------------------

    def codes_from(self, generated: Sequence[int]) -> list[int]:
        codes: list[int] = []
        for token in generated:
            token = int(token)
            if token in self.eos_ids:
                break
            if token < AUDIO_BASE:
                continue
            position = len(codes) % FRAME
            code = token - AUDIO_BASE - position * CODEBOOK
            if not 0 <= code < CODEBOOK:
                raise RuntimeError(
                    f"token {token} at frame position {position} is outside that "
                    "position's codebook; the frame stream has desynchronised"
                )
            codes.append(code)
        return codes[: (len(codes) // FRAME) * FRAME]

    def decode(self, codes: Sequence[int]):
        import torch

        level0, level1, level2 = [], [], []
        for base in range(0, len(codes), FRAME):
            level0.append(codes[base])
            level1.extend((codes[base + 1], codes[base + 4]))
            level2.extend((codes[base + 2], codes[base + 3], codes[base + 5], codes[base + 6]))
        hierarchy = [
            torch.tensor([lvl], dtype=torch.int32, device=self.device)
            for lvl in (level0, level1, level2)
        ]
        with torch.inference_mode():
            audio = self.snac.decode(hierarchy)
        return audio.squeeze().detach().float().cpu().numpy()

    # -- one call for a recipe -------------------------------------------------

    def synthesize_to_files(self, prompts: Sequence[Sequence[int]], out_wavs: Sequence[str],
                            *, min_frames: int = 6, **sampling) -> list[Optional[int]]:
        """Generate, decode and write each clip; `None` marks a failed item.

        A failed item costs one clip, never the batch: one desynced row out of
        sixteen must not send fifteen good clips back through the loop.
        """
        import soundfile as sf

        completions = self.generate(prompts, **sampling)
        rates: list[Optional[int]] = []
        for completion, out_wav in zip(completions, out_wavs):
            try:
                codes = self.codes_from(completion)
                if len(codes) < min_frames * FRAME:
                    raise RuntimeError("model produced (almost) no audio tokens")
                samples = self.decode(codes)
                if samples.size == 0:
                    raise RuntimeError("SNAC decoded an empty waveform")
                sf.write(out_wav, samples, SAMPLE_RATE)
                rates.append(SAMPLE_RATE)
            except Exception as exc:  # noqa: BLE001 — per-item isolation is the point
                print(f"  [snac_lm] item failed: {type(exc).__name__}: {exc}")
                rates.append(None)
        return rates


def pick_voice(voice_id: str, voices: Sequence[str], text: str = "") -> str:
    """`voice_id` when it names one of `voices`, else a stable choice from the text.

    The pipeline rotates preset names through `voice_id`; the probe and any
    caller that does not pass one get `"default"`, which maps to the first
    voice so a probe is reproducible.
    """
    if voice_id in voices:
        return voice_id
    lowered = {v.lower(): v for v in voices}
    if str(voice_id).lower() in lowered:
        return lowered[str(voice_id).lower()]
    return voices[0]


def run_batch(lm: SnacLM, build_prompt: Callable[[str, str], list[int]], texts, out_wavs,
              voice_ids, voices: Sequence[str], **sampling) -> list[Optional[int]]:
    prompts = [build_prompt(text, pick_voice(v, voices, text))
               for text, v in zip(texts, voice_ids)]
    rates = lm.synthesize_to_files(prompts, out_wavs, **sampling)
    if not any(rates):
        raise RuntimeError(f"{lm.repo} wrote no audio for any item in the batch")
    return rates
