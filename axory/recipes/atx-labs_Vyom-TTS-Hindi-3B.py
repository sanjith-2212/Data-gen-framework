"""Vyom-TTS-Hindi-3B (ATX Labs / OpenXFI) — hand-written recipe.

A 16-bit LoRA finetune of `unsloth/orpheus-3b-0.1-ft` on Hindi with a single
expressive female voice; SNAC 24 kHz, stock Orpheus token layout. The repo's
trust_remote_code `VyomForTTS` is a plain LlamaForCausalLM plus a
`generate_speech` helper, so the shared venv loads it as a Llama and the
batched generate/decode in `axory.recipe_support.snac_lm` does the rest.

PROMPT, from `modeling_vyom.build_inputs` (no speaker tag):

    [<start_of_human> 128259] + tokenizer(text, add_special_tokens=True)
    + [<|eot_id|> 128009, <end_of_human> 128260, <start_of_ai> 128261,
       <start_of_speech> 128257]

Generation stops at 128258, pad 128263 — the helper's defaults. Card sampling:
T=0.6, top_p=0.95, repetition_penalty=1.1.

VOICES: one (female); there is no speaker conditioning, so `voice_id` is ignored.
"""
PIP_PACKAGES = ["snac", "torch", "transformers", "soundfile", "numpy"]

HINDI_VOICES = ["female"]

_SAMPLING = dict(temperature=0.6, top_p=0.95, repetition_penalty=1.1)
MAX_BATCH = 32

_START_OF_HUMAN = 128259
_TAIL = [128009, 128260, 128261, 128257]


class _Runtime:
    def __init__(self, lm):
        self.lm = lm

    def prompt(self, text: str, speaker: str) -> list:
        ids = list(self.lm.tokenizer(text.strip(), add_special_tokens=True).input_ids)
        return [_START_OF_HUMAN] + ids + _TAIL


def load(hf_model_id: str, device: str):
    from axory.recipe_support.snac_lm import SnacLM

    return _Runtime(SnacLM(hf_model_id or "atx-labs/Vyom-TTS-Hindi-3B", device))


def _check_language(language: str) -> None:
    code = (language or "").strip().lower().split("-")[0]
    if code not in {"", "auto", "default", "hi"}:
        raise RuntimeError(f"Vyom-TTS-Hindi is Hindi-only, not {language!r}")


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    from axory.recipe_support.snac_lm import run_batch

    for language in languages or []:
        _check_language(language)
    return run_batch(runtime.lm, runtime.prompt, list(texts), list(out_wavs),
                     list(voice_ids), HINDI_VOICES, **_SAMPLING)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id],
                            languages=[language])[0]
    if rate is None:
        raise RuntimeError("Vyom-TTS produced no audio for this text")
    return rate
