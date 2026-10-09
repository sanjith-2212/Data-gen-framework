"""AI4Bharat Indic Parler-TTS — hand-written recipe.

Same `parler_tts` architecture as Parler-TTS Large v1 (see that recipe for why
it needs its own package and an isolated env), fine-tuned by AI4Bharat on
IndicTTS / Rasa / LIMMITS for 21 Indic languages plus English. Two differences
from the upstream checkpoints matter here:

* The description prompt and the transcript use DIFFERENT tokenizers. The
  transcript tokenizer ships in the repo (it knows Devanagari); the description
  is tokenised with the text encoder's own flan-t5 tokenizer, named in
  `config.text_encoder._name_or_path`. Using the repo tokenizer for both — what
  the Large-v1 recipe does, correctly for that checkpoint — feeds the encoder
  ids it was not trained on.
* The language is not a parameter. It is inferred from the script of the
  transcript, so Hindi text produces Hindi speech.

VOICES. The card lists four named Hindi speakers (Rohit, Divya, Aman, Rani)
that the checkpoint reproduces consistently. Beyond those, a description with
no name yields a voice sampled from the description's gender/pitch/pace, which
is how the model was mostly trained. `HINDI_VOICES` therefore holds the four
names plus eight unnamed voice "personas" (gender x pitch); the pipeline
rotates `voice_id` through them, and pace, expressivity and recording quality
are chosen deterministically from (voice, text) so a resume regenerates the
same description.

Batched generation returns padded audio; `return_dict_in_generate=True` gives
each item's true length so no clip carries the batch's trailing padding.
"""
PIP_PACKAGES = [
    "git+https://github.com/huggingface/parler-tts.git",
    "torch",
    "soundfile",
    "numpy<2",
    "sentencepiece",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.10"

import hashlib

import numpy as np
import soundfile as sf

MAX_BATCH = 16
_MAX_NEW_TOKENS = 1100   # ~12.8 s at 86 frames/s

NAMED = ("Rohit", "Divya", "Aman", "Rani")
_NAMED_GENDER = {"Rohit": "male", "Divya": "female", "Aman": "male", "Rani": "female"}
PERSONAS = (
    "male_low", "male_mid", "male_high", "male_deep",
    "female_low", "female_mid", "female_high", "female_bright",
)
HINDI_VOICES = list(NAMED) + list(PERSONAS)

_PITCH = {
    "low": "a low-pitched", "mid": "a moderate-pitched", "high": "a high-pitched",
    "deep": "a deep, low-pitched", "bright": "a bright, slightly high-pitched",
}
_PACES = ("slightly slowly", "at a moderate speed", "at a moderate pace",
          "slightly fast", "fast")
_STYLES = ("monotone", "slightly expressive", "expressive and animated",
           "calm and clear", "conversational")
_QUALITY = (
    "The recording is of very high quality, with the speaker's voice sounding clear and very close up.",
    "The recording is very clear with almost no background noise.",
    "The recording has slight background noise and a little reverberation.",
    "The audio is clear but sounds slightly distant.",
)


class _Runtime:
    def __init__(self, model, tokenizer, description_tokenizer, device, rate):
        self.model = model
        self.tokenizer = tokenizer
        self.description_tokenizer = description_tokenizer
        self.device = device
        self.rate = rate


def _description(voice: str, text: str) -> str:
    voice = voice if voice in HINDI_VOICES else NAMED[0]
    digest = hashlib.sha256(f"{voice}\x00{text}".encode("utf-8")).digest()
    pace = _PACES[digest[0] % len(_PACES)]
    style = _STYLES[digest[1] % len(_STYLES)]
    quality = _QUALITY[digest[2] % len(_QUALITY)]
    if voice in NAMED:
        return (f"{voice}'s voice is {style} and delivered {pace}, "
                f"with a moderate pitch. {quality}")
    gender, pitch = voice.split("_", 1)
    return (f"A {gender} speaker with {_PITCH[pitch]} voice delivers {style} "
            f"speech {pace}. {quality}")


def load(hf_model_id: str, device: str):
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    dtype = torch.bfloat16 if target == "cuda" else torch.float32
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        hf_model_id, torch_dtype=dtype,
    ).to(target).eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    description_tokenizer = AutoTokenizer.from_pretrained(
        model.config.text_encoder._name_or_path
    )
    for tok in (tokenizer, description_tokenizer):
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
    return _Runtime(model, tokenizer, description_tokenizer, target,
                    int(model.config.sampling_rate))


def _run(runtime, texts, out_wavs, voices) -> list:
    import torch

    descriptions = [_description(v, t) for v, t in zip(voices, texts)]
    described = runtime.description_tokenizer(
        descriptions, return_tensors="pt", padding=True,
    ).to(runtime.device)
    prompted = runtime.tokenizer(
        texts, return_tensors="pt", padding=True,
    ).to(runtime.device)

    digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).digest()
    torch.manual_seed(int.from_bytes(digest[:8], "big"))

    with torch.inference_mode():
        out = runtime.model.generate(
            input_ids=described.input_ids,
            attention_mask=described.attention_mask,
            prompt_input_ids=prompted.input_ids,
            prompt_attention_mask=prompted.attention_mask,
            max_new_tokens=_MAX_NEW_TOKENS,
            do_sample=True,
            return_dict_in_generate=True,
        )
    audios = out.sequences
    lengths = getattr(out, "audios_length", None)

    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            samples = audios[index].detach().float().cpu().numpy().squeeze()
            if lengths is not None:
                samples = samples[: int(lengths[index])]
            if samples.size < runtime.rate // 4:
                raise RuntimeError("empty")
            sf.write(out_wav, samples.astype("float32"), runtime.rate)
            rates.append(runtime.rate)
        except Exception:
            rates.append(None)
    if not any(rates):
        raise RuntimeError("Indic Parler-TTS wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [str(voice_id)])[0]
    if rate is None:
        raise RuntimeError("Indic Parler-TTS produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(runtime, list(texts), list(out_wavs), [str(v) for v in voice_ids])
