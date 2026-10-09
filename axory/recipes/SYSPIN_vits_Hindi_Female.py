"""SYSPIN Hindi VITS, female + male — hand-written recipe.

SYSPIN (IISc / ARTPARK; the LIMMITS'23 corpus) trained single-speaker Coqui VITS
voices for Hindi, ~30 h each, published as `SYSPIN/vits_Hindi_Female` and
`SYSPIN/vits_Hindi_Male` (Coqui checkpoint + config). One row serves both:
`voice_id` "female" / "male" selects the checkpoint, and both are resident.

Not the TorchScript twins (`SYSPIN/tts_vits_coquiai_Hindi*`): those were traced
with the example sentence's length baked in as a constant (`x_lengths = 141`),
so any longer input is silently cut — every test clip lost its last word — and
the trace also pins tensors to CPU.

Same `coqui-tts` environment as the AI4Bharat Indic-TTS recipe (see the pin
notes there). Grapheme model: digits are spelled out in Hindi first, because
the charset has no digits and the tokenizer drops unknown characters silently.
"""
PIP_PACKAGES = ["torch==2.8.0", "torchaudio==2.8.0", "transformers>=4.57,<5",
                "coqui-tts>=0.27,<0.28", "soundfile"]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES: list = []

import re

import numpy as np
import soundfile as sf

SAMPLE_RATE = 22050
_REPOS = {"female": "SYSPIN/vits_Hindi_Female", "male": "SYSPIN/vits_Hindi_Male"}
HINDI_VOICES = ["female", "male"]
_UNSPECIFIED = {"", "auto", "default", "und", "unknown"}

_ONES = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह "
    "सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस "
    "उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस "
    "इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
    "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ "
    "चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर "
    "पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी "
    "पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानबे बानबे तिरानबे चौरानबे "
    "पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()


def _hindi_number(n: int) -> str:
    if n < 100:
        return _ONES[n]
    parts = []
    for value, word in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= value:
            parts.append(f"{_hindi_number(n // value)} {word}")
            n %= value
    if n:
        parts.append(_ONES[n])
    return " ".join(parts)


def _normalise(text: str) -> str:
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    def spell(match):
        digits = match.group(0)
        if len(digits) > 9:
            return " " + " ".join(_ONES[int(d)] for d in digits) + " "
        return f" {_hindi_number(int(digits))} "

    text = re.sub(r"\d+", spell, text)
    text = text.replace("।", ".").replace("॥", ".")
    return " ".join(text.split())


class _Runtime:
    def __init__(self):
        self.voices = {}


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import hf_hub_download
    from TTS.utils.synthesizer import Synthesizer

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    runtime = _Runtime()
    for name, repo in _REPOS.items():
        runtime.voices[name] = Synthesizer(
            tts_checkpoint=hf_hub_download(repo, "best_model.pth"),
            tts_config_path=hf_hub_download(repo, "config.json"),
            use_cuda=use_cuda,
        )
    return runtime


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    requested = (language or "").strip().lower()
    if requested not in _UNSPECIFIED and requested[:2] != "hi":
        raise RuntimeError(f"SYSPIN Hindi VITS only speaks Hindi, asked for {language!r}")
    name = str(voice_id or "").strip()
    synthesizer = runtime.voices[name if name in runtime.voices else HINDI_VOICES[0]]
    samples = np.asarray(synthesizer.tts(_normalise(text)), dtype="float32")
    if samples.size == 0:
        raise RuntimeError("SYSPIN VITS produced no audio")
    sf.write(out_wav, samples, SAMPLE_RATE)
    return SAMPLE_RATE
