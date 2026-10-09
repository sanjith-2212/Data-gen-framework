"""Veena (Maya Research) — hand-written recipe.

A 3B Llama finetune in the Orpheus mould (SNAC 24 kHz, audio tokens from
128266), Hindi + English. The card advertises four speakers addressed by a
special token (`<spk_kavya>`, `<spk_agastya>`, `<spk_maitri>`, `<spk_vinaya>`);
the tokenizer actually carries eleven (also apsara, charu, ishana, kyra, mohini,
varun, soumya), all real single tokens.

THE SPEAKER TOKEN BARELY CONDITIONS THIS CHECKPOINT. Measured on 33 Hindi clips
(three per name, WavLM x-vector cosine and median pYIN F0): nearly every name
yields the same female voice (205-252 Hz), with a male voice (113-140 Hz)
appearing at random about a third of the time — `agastya`, the card's male
name, came out female three times out of three, and `agastya`, `ishana`,
`varun` and `mohini` are one voice (cross-name cosine 0.98+). Only `maitri` held
one identity across all six clips it produced (within-name cosine 0.96, all
female). Rotating the pipeline through the card's names would therefore write
eleven speaker labels onto roughly two voices, chosen by chance — false
metadata. The recipe pins `maitri` and the catalog lists the model as a single
voice; anything passed as `voice_id` is ignored.

PROMPT, from the model card:

    [START_OF_HUMAN 128259] tok("<spk_{speaker}> {text}")
    [END_OF_HUMAN 128260, START_OF_AI 128261, START_OF_SPEECH 128257]

and generation stops on END_OF_SPEECH (128258) or END_OF_AI (128262). The card's
sampling is T=0.4, top_p=0.9, repetition_penalty=1.05. The card loads the model
in 4-bit; bf16 is used here because quantisation would cost quality for no
reason on a 96 GB card, and bitsandbytes is one more dependency to break.

Runs in the shared venv; the batched generate/decode lives in
`axory.recipe_support.snac_lm`.
"""
PIP_PACKAGES = ["snac", "torch", "transformers", "soundfile", "numpy"]

_START_HUMAN, _END_HUMAN = 128259, 128260
_START_AI, _START_SPEECH = 128261, 128257

# One entry on purpose — see the docstring. `pick_voice` maps anything else here.
HINDI_VOICES = ["maitri"]

_SAMPLING = dict(temperature=0.4, top_p=0.9, repetition_penalty=1.05)


class _Runtime:
    def __init__(self, lm):
        self.lm = lm

    def prompt(self, text: str, speaker: str) -> list:
        body = self.lm.encode(f"<spk_{speaker}> {text}")
        return [_START_HUMAN] + body + [_END_HUMAN, _START_AI, _START_SPEECH]


def load(hf_model_id: str, device: str):
    from axory.recipe_support.snac_lm import END_OF_AI, END_OF_SPEECH, SnacLM

    return _Runtime(SnacLM(hf_model_id, device, eos_ids=(END_OF_SPEECH, END_OF_AI)))


def _check_language(language: str) -> None:
    code = (language or "").strip().lower().split("-")[0]
    if code not in {"", "auto", "default", "hi", "en"}:
        raise RuntimeError(f"Veena speaks Hindi and English, not {language!r}")


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    from axory.recipe_support.snac_lm import run_batch

    for language in languages:
        _check_language(language)
    return run_batch(runtime.lm, runtime.prompt, list(texts), list(out_wavs),
                     list(voice_ids), HINDI_VOICES, **_SAMPLING)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id],
                            languages=[language])[0]
    if rate is None:
        raise RuntimeError("Veena produced no audio for this text")
    return rate


MAX_BATCH = 32
