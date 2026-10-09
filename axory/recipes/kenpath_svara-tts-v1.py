"""Svara-TTS v1 (Kenpath) — hand-written recipe.

An Orpheus finetune of `canopylabs/3b-hi-ft-research_release` covering 18 Indic
languages plus Indian English, trained on SYSPIN, RASA, IndicTTS and SPICOR
(~50 speakers). Speakers are addressed as `"<Language> (<Gender>)"`, one male
and one female per language — 38 names in all, listed in Kenpath's own
`assets/voices/svara-tts-v1.yaml` (github.com/Kenpath/svara-tts-inference).

PROMPT, from that repo's `tts_engine/encoder.py` (standard, non-cloning path):

    [BOS 128000]
    [START_OF_HUMAN 128259, <|audio|> 156939, tok("<speaker>: <text>"),
     END_OF_HUMAN 128260, END_OF_TURN 128009]
    [START_OF_AI 128261, START_OF_SPEECH 128257]

which differs from base Orpheus by the leading BOS and the `<|audio|>` marker
inside the human turn. Sampling defaults are the inference server's: T=0.75,
top_p=0.9, repetition_penalty=1.1.

VOICES FOR HINDI. `Hindi (Male)` and `Hindi (Female)` are the native pair. The
card calls the model "code-switch aware" and the Hindi-belt languages
(Bhojpuri, Magahi, Maithili, Chhattisgarhi) share Devanagari and most of the
lexicon, so their speakers read Hindi text as Hindi in a regional voice. Ten
voices for one row instead of two, which is what the operator asked for.

Measured, not assumed (Whisper CER on Hindi sentences, median pYIN F0):
  * The ten listed voices: CER 0.02-0.18, and each keeps its identity — the
    female voices sit at 178-246 Hz, the males at 135-169 Hz, consistently
    across clips, with distinct pitch per language label.
  * The other 28 names (Marathi, Nepali, Sanskrit, Dogri, Bodo, and the
    non-Devanagari languages) also read Hindi intelligibly (CER 0.00-0.13), but
    *every one of them*, male or female, lands at 150-200 Hz: given Hindi text
    they collapse onto one generic voice. Listing them would put 28 labels on
    roughly one speaker, so they are left out.

Runs in the shared venv (a plain Llama + `snac`) and imports the batched
Orpheus-family machinery from `axory.recipe_support.snac_lm`.
"""
PIP_PACKAGES = ["snac", "torch", "transformers", "soundfile", "numpy"]

_BOS = 128000
_AUDIO_MARK = 156939
_START_HUMAN, _END_HUMAN, _END_TURN = 128259, 128260, 128009
_START_AI, _START_SPEECH = 128261, 128257

# Native pair first: "default" maps to the first entry.
HINDI_VOICES = [
    "Hindi (Female)", "Hindi (Male)",
    "Bhojpuri (Female)", "Bhojpuri (Male)",
    "Magahi (Female)", "Magahi (Male)",
    "Maithili (Female)", "Maithili (Male)",
    "Chhattisgarhi (Female)", "Chhattisgarhi (Male)",
]

_SAMPLING = dict(temperature=0.75, top_p=0.9, repetition_penalty=1.1)


class _Runtime:
    def __init__(self, lm):
        self.lm = lm

    def prompt(self, text: str, speaker: str) -> list:
        body = self.lm.encode(f"{speaker}: {text}")
        return ([_BOS, _START_HUMAN, _AUDIO_MARK] + body + [_END_HUMAN, _END_TURN]
                + [_START_AI, _START_SPEECH])


def load(hf_model_id: str, device: str):
    from axory.recipe_support.snac_lm import SnacLM

    lm = SnacLM(hf_model_id, device)
    if lm.tokenizer.convert_tokens_to_ids("<|audio|>") != _AUDIO_MARK:
        raise RuntimeError("svara tokenizer has no <|audio|> token at id 156939")
    return _Runtime(lm)


def _check_language(language: str) -> None:
    code = (language or "").strip().lower().split("-")[0]
    if code not in {"", "auto", "default", "hi"}:
        raise RuntimeError(
            f"this recipe drives Svara for Hindi only, not {language!r}"
        )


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
        raise RuntimeError("Svara produced no audio for this text")
    return rate


# 3B Llama in bf16 (~6.5 GB) + KV cache for 1200-token continuations.
MAX_BATCH = 32
