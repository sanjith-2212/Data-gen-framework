"""NVIDIA MagpieTTS Multilingual 357M — hand-written recipe.

An encoder-decoder transformer over NanoCodec tokens (22.05 kHz), driven
through NeMo's `MagpieTTSModel`. The checkpoint is a single `.nemo` archive;
`from_pretrained` resolves it from the Hub and also pulls the codec
(`nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps`).

VOICES. Five fixed speakers, selected by index — the card's map is
Aria=0, Jason=1, John=2, Leo=3, Sofia=4 — and every one of them speaks all 12
languages including Hindi (the Hindi data is Kathbath). Zero-shot cloning was
removed from this release, so `voice_id` is always a preset name.

LANGUAGE. `language="hi"` selects the Hindi tokenizer/G2P path; `apply_TN`
runs NeMo's text normaliser, which expands numerals in Hindi.

TOKENIZER BUG. NeMo 3.0.0's `LANGUAGE_TOKENIZER_MAP["hi"]` lists
`hindi_chartokenizer` / `hindi`, but the v2607 checkpoint names its Hindi
tokenizer `hindi_phoneme`. No candidate matches, `get_tokenizer_for_language`
falls back to `english_phoneme`, and Devanagari comes out as an empty phoneme
sequence: a 1.7 s blip for a 6 s sentence, or an IndexError. `load()` puts
`hindi_phoneme` first in the map.

BATCHING. `do_tts` is one utterance per call, but it is a thin loop over
`generate_speech`, which takes a padded (B, T) text batch with per-item
`speaker_indices`, and the codec decodes a batch with per-item lengths. Clips
here are short enough to be one chunk, so `synthesize_batch` tokenises each
text, pads, and runs one `generate_speech`; any text the chunker splits goes
through `do_tts` on its own.
"""
# The `[tts]` extra spelled out rather than requested, so each piece installs
# (and fails) on its own. `pyopenjtalk` is needed even for Hindi: the model
# config instantiates every language's G2P at load, Japanese included.
PIP_PACKAGES = [
    "torch==2.11.0", "torchaudio==2.11.0", "nemo_toolkit>=3.0.0",
    "einops", "janome", "jieba", "librosa>=0.10.1", "matplotlib",
    "nemo_text_processing", "nltk", "pandas", "pypinyin", "pypinyin-dict",
    "braceexpand", "kaldialign", "lhotse>=1.33.0", "sacrebleu", "scipy",
    "soundfile", "whisper_normalizer", "datasets>=3.2.0", "sentencepiece<1.0.0",
    "hydra-core>1.3,<=1.3.2", "lightning>2.2.1,<=2.4.0", "omegaconf<=2.3",
    "torchmetrics>=0.11.0", "transformers", "webdataset>=0.2.86",
    "wandb", "nv_one_logger_core>=2.3.1", "nv_one_logger_training_telemetry>=2.3.1",
    "nv_one_logger_pytorch_lightning_integration>=2.3.1", "pyopenjtalk",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"

import numpy as np
import soundfile as sf

SPEAKERS = {"Aria": 0, "Jason": 1, "John": 2, "Leo": 3, "Sofia": 4}
HINDI_VOICES = list(SPEAKERS)
MAX_BATCH = 32
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, rate):
        self.model = model
        self.rate = rate


def load(hf_model_id: str, device: str):
    import torch
    from nemo.collections.tts.models import MagpieTTSModel
    from nemo.collections.tts.parts.utils import tts_dataset_utils

    mapping = tts_dataset_utils.LANGUAGE_TOKENIZER_MAP
    hindi = list(mapping.get("hi") or [])
    if "hindi_phoneme" not in hindi:
        mapping["hi"] = ["hindi_phoneme"] + hindi

    model = MagpieTTSModel.from_pretrained(hf_model_id)
    target = "cuda" if str(device).startswith("cuda") else "cpu"
    model = model.to(target).eval()
    rate = int(getattr(model, "output_sample_rate", 0)
               or getattr(getattr(model, "cfg", None), "sample_rate", 0) or 22050)
    return _Runtime(model, rate)


def _lang(language: str) -> str:
    code = (language or "").strip().lower()
    return "hi" if code in _UNSPECIFIED else code[:2]


def _write(runtime, samples, out_wav: str):
    samples = samples.detach().float().cpu().numpy().astype("float32").squeeze()
    if samples.size < runtime.rate // 4:
        return None
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate


def _single(runtime, text, out_wav, speaker, lang):
    import torch

    with torch.inference_mode():
        audio, audio_len = runtime.model.do_tts(
            text, language=lang, apply_TN=True, speaker_index=speaker,
        )
    return _write(runtime, audio[0, : int(audio_len[0])], out_wav)


def _run(runtime, texts, out_wavs, speakers, lang) -> list:
    import torch
    from nemo.collections.tts.parts.utils.tts_dataset_utils import (
        chunk_text_for_inference, get_tokenizer_for_language,
    )

    model = runtime.model
    names = list(model.tokenizer.tokenizers.keys())
    tokenizer_name = get_tokenizer_for_language(lang, names)
    rates = [None] * len(texts)
    batch_idx, tokens, lens = [], [], []
    for i, text in enumerate(texts):
        try:
            normalized = model._get_normalized_text(transcript=text, language=lang)
        except Exception:
            normalized = text
        chunks, chunk_lens, _ = chunk_text_for_inference(
            text=normalized, language=lang, tokenizer_name=tokenizer_name,
            text_tokenizer=model.tokenizer, eos_token_id=model.eos_id,
        )
        if len(chunks) == 1:
            batch_idx.append(i); tokens.append(chunks[0]); lens.append(int(chunk_lens[0]))
        else:
            try:
                rates[i] = _single(runtime, text, out_wavs[i], speakers[i], lang)
            except Exception:
                rates[i] = None
    if batch_idx:
        width = max(lens)
        text = torch.zeros((len(batch_idx), width), dtype=torch.long)
        for row, tok in enumerate(tokens):
            text[row, : tok.shape[0]] = tok
        batch = {
            "text": text.to(model.device),
            "text_lens": torch.tensor(lens, device=model.device, dtype=torch.long),
            "speaker_indices": [speakers[i] for i in batch_idx],
        }
        with torch.inference_mode():
            state = model.create_chunk_state(batch_size=len(batch_idx))
            out = model.generate_speech(
                batch, chunk_state=state, end_of_text=[True] * len(batch_idx),
                beginning_of_text=True, use_cfg=True,
                use_local_transformer_for_inference=True,
            )
            audio, audio_lens, _ = model._codec_helper.codes_to_audio(
                out.predicted_codes, out.predicted_codes_lens,
            )
        for row, i in enumerate(batch_idx):
            try:
                rates[i] = _write(runtime, audio[row, : int(audio_lens[row])], out_wavs[i])
            except Exception:
                rates[i] = None
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [SPEAKERS.get(str(voice_id), 0)],
                _lang(language))[0]
    if rate is None:
        raise RuntimeError("MagpieTTS produced no audio")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    lang = _lang(languages[0] if languages else "hi")
    rates = _run(runtime, list(texts), list(out_wavs),
                 [SPEAKERS.get(str(v), 0) for v in voice_ids], lang)
    if not any(rates):
        raise RuntimeError("MagpieTTS wrote no audio for any item in the batch")
    return rates
