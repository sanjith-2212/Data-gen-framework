"""snorTTS-Indic-v0 (snorbyte) — hand-written recipe.

A Llama-3.2-3B finetuned from `canopylabs/3b-hi-pretrain-research_release`
on nine Indic languages, SNAC 24 kHz, Orpheus token layout.

PROMPT, from the model card ("Speaker Specific", recommended):

    "<custom_token_3><|begin_of_text|>{language}{speaker_id}: {utterance}"
    "<|eot_id|><custom_token_4><custom_token_5><custom_token_1>"

tokenized with `add_special_tokens=False`; generation stops at
<custom_token_2> (128258). Card sampling: T=0.4, top_p=0.9,
repetition_penalty=1.05.

SPEAKERS. The card lists three Hindi speakers — `hindi159`, `hindi49`,
`hindi43` — and says utterances "can be in native language of the speaker,
multi-lingual, or code-switched", i.e. cross-lingual voice transfer is a
supported mode. Measured on Hindi text, it does not add voices: all 21 non-Hindi
speaker ids (tamil188, kannada142, marathi205, ...) produce one male voice at
108-124 Hz that SpeechBrain ECAPA clusters with `hindi159` (average-link cosine
>= 0.6; the same test splits Svara's ten voices into exactly ten clusters).
Listing them would put 22 labels on one speaker, so only the three native
Hindi ids are used — which ECAPA and pitch confirm are distinct: hindi159
(male, ~108 Hz), hindi43 (male, ~147 Hz), hindi49 (female, ~244 Hz). All three
read Hindi cleanly (Whisper CER median ~0.05).

The card's optional post-processing (a sox tempo speed-up of 1.05-1.25x and
DeepFilterNet denoising) is not applied: both would alter the generator's raw
output, which is the thing a spoof detector is meant to learn.

Runs in the shared venv; batched generate/decode in
`axory.recipe_support.snac_lm`.
"""
PIP_PACKAGES = ["snac", "torch", "transformers", "soundfile", "numpy"]

# Native Hindi speakers first; "default" maps to the first entry.
HINDI_VOICES = ["hindi159", "hindi49", "hindi43"]

_SAMPLING = dict(temperature=0.4, top_p=0.9, repetition_penalty=1.05)


class _Runtime:
    def __init__(self, lm):
        self.lm = lm

    def prompt(self, text: str, speaker: str) -> list:
        return self.lm.encode(
            f"<custom_token_3><|begin_of_text|>{speaker}: {text}"
            "<|eot_id|><custom_token_4><custom_token_5><custom_token_1>"
        )


def load(hf_model_id: str, device: str):
    from axory.recipe_support.snac_lm import SnacLM

    return _Runtime(SnacLM(hf_model_id, device))


def _check_language(language: str) -> None:
    code = (language or "").strip().lower().split("-")[0]
    if code not in {"", "auto", "default", "hi"}:
        raise RuntimeError(f"this recipe drives snorTTS for Hindi only, not {language!r}")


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
        raise RuntimeError("snorTTS produced no audio for this text")
    return rate


MAX_BATCH = 32
