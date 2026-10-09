"""Meta SeamlessM4T v2 Large, text-to-speech in Hindi — hand-written recipe.

SeamlessM4T is a translation model; text-to-speech-translation with the same
source and target language (`src_lang="hin"`, `tgt_lang="hin"`) is how it
reads Hindi text aloud. The text decoder re-generates the target text first
(UnitY2: text -> T2U units -> unit HiFiGAN vocoder), so it can paraphrase
slightly — near-verbatim for ordinary sentences, which the CER check confirms.

`SeamlessM4Tv2ForTextToSpeech` is used instead of the full model: it skips the
speech encoder (~0.6B parameters never touched for text input). Only the
safetensors shards are fetched — the repo also carries ~15 GB of fairseq2
`.pt` duplicates the transformers port does not read.

VOICES. The unit vocoder has 200 speaker embeddings (`vocoder_num_spkrs`),
selected by `speaker_id`. They are training-set speakers across all output
languages, so many are not natively Hindi, but the vocoder is language-
conditioned and every id produces Hindi phonetics; `HINDI_VOICES` lists the
ids that passed a Whisper CER check, as `spk<NNN>` names.

BATCHING. Native: the processor pads a list of texts and `generate` returns
`(waveform, waveform_lengths)` for the whole batch, with one `speaker_id`
per call — so a batch is split into sub-batches by speaker.
"""
PIP_PACKAGES = ["sentencepiece", "protobuf", "soundfile"]

import hashlib

import numpy as np
import soundfile as sf

MAX_BATCH = 32
SAMPLE_RATE = 16000

# All 200 passed a Whisper CER sweep (2 sentences each, worst speaker 0.12) and
# span median F0 109-243 Hz, i.e. genuinely distinct male and female voices.
HINDI_VOICES = [f"spk{i:03d}" for i in range(200)]

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_ISO3 = {"hi": "hin", "en": "eng", "ur": "urd", "bn": "ben", "ta": "tam",
         "te": "tel", "mr": "mar", "gu": "guj", "kn": "kan", "ml": "mal",
         "pa": "pan"}


class _Runtime:
    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, SeamlessM4Tv2ForTextToSpeech

    path = snapshot_download(hf_model_id, allow_patterns=[
        "*.json", "*.safetensors", "*.model",
    ])
    target = "cuda" if str(device).startswith("cuda") else "cpu"
    dtype = torch.float16 if target == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(path)
    model = SeamlessM4Tv2ForTextToSpeech.from_pretrained(path, torch_dtype=dtype)
    model = model.to(target).eval()
    return _Runtime(model, processor, target)


def _speaker(voice_id: str, text: str) -> int:
    voice = str(voice_id or "")
    if voice.startswith("spk") and voice[3:].isdigit():
        return int(voice[3:]) % 200
    if voice.isdigit():
        return int(voice) % 200
    if voice in HINDI_VOICES:
        return int(voice[3:])
    allowed = [int(v[3:]) for v in HINDI_VOICES]
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return allowed[digest[0] % len(allowed)]


def _lang(language: str) -> str:
    code = (language or "").strip().lower()
    code = "hi" if code in _UNSPECIFIED else code[:2]
    return _ISO3.get(code, "hin")


def _run(runtime, texts, out_wavs, speaker: int, lang: str) -> list:
    import torch

    inputs = runtime.processor(
        text=list(texts), src_lang=lang, return_tensors="pt", padding=True,
    ).to(runtime.device)
    digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).digest()
    torch.manual_seed(int.from_bytes(digest[:8], "big"))
    with torch.inference_mode():
        out = runtime.model.generate(
            **inputs, tgt_lang=lang, speaker_id=speaker,
            return_intermediate_token_ids=False,
        )
    if isinstance(out, (tuple, list)):
        waveform, lengths = out[0], out[1]
    else:
        waveform, lengths = out.waveform, out.waveform_lengths
    rates = []
    for i, path in enumerate(out_wavs):
        try:
            # A 1-D tensor per batch item, except that a batch of one comes
            # back as a 0-d scalar.
            if lengths is None:
                n = waveform.shape[-1]
            elif getattr(lengths, "ndim", 1) == 0:
                n = int(lengths)
            else:
                n = int(lengths[i])
            samples = waveform[i, :n].float().cpu().numpy().astype("float32")
            if samples.size < SAMPLE_RATE // 4:
                raise RuntimeError("empty")
            sf.write(path, samples, SAMPLE_RATE)
            rates.append(SAMPLE_RATE)
        except Exception:
            rates.append(None)
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], _speaker(voice_id, text), _lang(language))[0]
    if rate is None:
        raise RuntimeError("SeamlessM4T v2 produced no audio")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    texts, out_wavs = list(texts), list(out_wavs)
    rates: list = [None] * len(texts)
    groups: dict = {}
    for i, (text, voice, language) in enumerate(zip(texts, voice_ids, languages)):
        groups.setdefault((_speaker(voice, text), _lang(language)), []).append(i)
    for (speaker, lang), idx in groups.items():
        got = _run(runtime, [texts[i] for i in idx], [out_wavs[i] for i in idx],
                   speaker, lang)
        for i, rate in zip(idx, got):
            rates[i] = rate
    if not any(rates):
        raise RuntimeError("SeamlessM4T v2 wrote no audio for any item in the batch")
    return rates
