"""AI4Bharat Indic-TTS, Hindi (FastPitch + HiFi-GAN) — hand-written recipe.

The Indic-TTS v1 checkpoints (AI4Bharat / IIT Madras, MIT licence; the SEA-Spoof
and LRLspoof baselines) are not on the Hugging Face Hub. They ship as one zip
per language on the GitHub release `v1-checkpoints-release`; `hi.zip` holds a
Coqui FastPitch acoustic model with two speakers (`female`, `male`) and a Coqui
HiFi-GAN vocoder, both at 22.05 kHz. `load()` downloads and unpacks it once into
a cache directory (`AXORY_EXTRA_CACHE`, default `<HF_HOME>/../extra`).

PSEUDO HUB ID. The row is keyed `AI4Bharat/Indic-TTS-hi`, which is not a Hub
repo. That is fine for this recipe, but the solver's
`assert_hub_download_access` probe reads the Hub's "401 / repository not found"
as a gated repo and quarantines the id, so production needs the solver to skip
that probe for this id (see the agent report).

Driven through the maintained `coqui-tts` fork's `Synthesizer`, the same entry
point the upstream `inference` server uses. The checkpoint's config points its
speakers file at a training-machine path, so a patched copy of the config is
written next to it with the real path.

TEXT. Grapheme model; characters outside its set are dropped silently. Digits
are not in the set (except a stray "2" and "8"), so numbers are spelled out in
Hindi words before synthesis, and danda becomes a full stop, matching training.
"""
# Pinned as a set: coqui-tts 0.27 imports `isin_mps_friendly`, which
# transformers 5 removed, and an unpinned torchaudio resolves to a different
# release than an unpinned torch (2.11 vs 2.14 here), which fails at import.
# 2.8 rather than newer: from torch 2.9 coqui-tts refuses to import without
# torchcodec, which needs FFmpeg shared libraries this host does not have, and
# 2.8's PyPI wheel is cu128 with sm_120 kernels.
PIP_PACKAGES = ["torch==2.8.0", "torchaudio==2.8.0", "transformers>=4.57,<5",
                "coqui-tts>=0.27,<0.28", "soundfile"]

ISOLATED_ENV = True
# Weights are the AI4Bharat GitHub release, not a Hub repo; the id is a name.
NOT_ON_HUB = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES: list = []

import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 22050
_RELEASE = (
    "https://github.com/AI4Bharat/Indic-TTS/releases/download/"
    "v1-checkpoints-release/{lang}.zip"
)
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


def _cache_root() -> Path:
    explicit = os.getenv("AXORY_EXTRA_CACHE")
    if explicit:
        return Path(explicit)
    hf_home = os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(hf_home).parent / "extra"


def _fetch(lang: str) -> Path:
    import urllib.request

    root = _cache_root() / "ai4bharat_indictts"
    target = root / lang
    if (target / "fastpitch" / "best_model.pth").is_file() and \
            (target / "hifigan" / "best_model.pth").is_file():
        return target
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{lang}.zip"
    if not archive.is_file():
        tmp = archive.with_suffix(".zip.part")
        urllib.request.urlretrieve(_RELEASE.format(lang=lang), tmp)
        tmp.replace(archive)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(root)
    archive.unlink(missing_ok=True)
    return target


class _Runtime:
    def __init__(self, synthesizer):
        self.synthesizer = synthesizer


def load(hf_model_id: str, device: str):
    import torch
    from TTS.utils.synthesizer import Synthesizer

    base = _fetch("hi")
    fastpitch = base / "fastpitch"
    config = json.loads((fastpitch / "config.json").read_text(encoding="utf-8"))
    config["speakers_file"] = str(fastpitch / "speakers.pth")
    config.setdefault("model_args", {})["speakers_file"] = str(fastpitch / "speakers.pth")
    patched = fastpitch / "config.patched.json"
    patched.write_text(json.dumps(config), encoding="utf-8")

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    synthesizer = Synthesizer(
        tts_checkpoint=str(fastpitch / "best_model.pth"),
        tts_config_path=str(patched),
        tts_speakers_file=str(fastpitch / "speakers.pth"),
        vocoder_checkpoint=str(base / "hifigan" / "best_model.pth"),
        vocoder_config=str(base / "hifigan" / "config.json"),
        use_cuda=use_cuda,
    )
    return _Runtime(synthesizer)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    requested = (language or "").strip().lower()
    if requested not in _UNSPECIFIED and requested[:2] != "hi":
        raise RuntimeError(f"Indic-TTS hi only speaks Hindi, asked for {language!r}")
    speaker = str(voice_id or "").strip()
    speaker = speaker if speaker in HINDI_VOICES else HINDI_VOICES[0]
    wav = runtime.synthesizer.tts(_normalise(text), speaker_name=speaker)
    samples = np.asarray(wav, dtype="float32")
    if samples.size == 0:
        raise RuntimeError("Indic-TTS produced no audio")
    sf.write(out_wav, samples, SAMPLE_RATE)
    return SAMPLE_RATE
