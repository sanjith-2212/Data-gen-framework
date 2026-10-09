"""DhVaani-0.5 (ARTPARK / IISc) — hand-written recipe.

A ZipVoice (123M flow-matching, k2-fsa) finetune for 27 Indian languages with
a 1058-character tokenizer (`tokens.txt`, one code point per token, no
normalisation). Cloning-only: reference clip *plus its transcript* (.txt
sidecar) are the prompt. 24 kHz output through the stock Vocos mel-24kHz.

The repo bundles a trimmed inference-only `zipvoice` package under `_backend/`
(only the "simple" char tokenizer is real); we put that directory first on
sys.path and check that `zipvoice` really resolves there — a k2-fsa/ZipVoice
or LuxTTS checkout uses the same package name. Weights: `model.safetensors`
with a `model.` prefix, architecture from `model.json`.

Batching: `ZipVoice.sample` takes lists of token sequences and padded prompt
features with lengths, so `synthesize_batch` runs one sample() over B prompts
(each item its own reference) and vocodes item by item, trimmed to its
predicted length. Per-item prompt preparation mirrors upstream
`generate_sentence`: drop >1 s internal silences, add 200 ms trailing silence,
RMS-boost quiet prompts to 0.1, `add_punctuation` on both texts; 16 steps,
guidance 1.0, t_shift 0.5. No chunking: clips are at most ~11 s.

As in the k2-fsa_ZipVoice recipe, the output is NOT attenuated back to the
prompt's loudness (quiet references would push good clips under the silence
floor), and file I/O goes through soundfile (torchaudio>=2.9 needs torchcodec).
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "soundfile",
    "safetensors",
    "einops",
    "vocos",
    "huggingface_hub",
    "pydub",
    "packaging",
    # zipvoice/utils/common.py imports SummaryWriter at module scope.
    "tensorboard",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.10"
SOURCE_CLONES: list = []

import os

_REPO = "ARTPARK-IISc/DhVaani-0.5"
_NUM_STEP = 16
_GUIDANCE = 1.0
_T_SHIFT = 0.5
_SPEED = 1.0
_TARGET_RMS = 0.1
_FEAT_SCALE = 0.1
_MAX_REF_SEC = 12.0
MAX_BATCH = 32

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


def _reference(voice_id):
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    return candidate if os.path.isfile(candidate) else None


def _reference_text(path):
    try:
        with open(os.path.splitext(path)[0] + ".txt", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def _import_backend(root):
    import sys

    backend = os.path.join(root, "_backend")
    for name in [m for m in sys.modules if m == "zipvoice" or m.startswith("zipvoice.")]:
        del sys.modules[name]
    if backend in sys.path:
        sys.path.remove(backend)
    sys.path.insert(0, backend)
    import zipvoice

    # Compare unresolved paths: HF snapshot files are symlinks into blobs/.
    if os.path.dirname(os.path.abspath(zipvoice.__file__)) != os.path.join(backend, "zipvoice"):
        raise RuntimeError(f"`zipvoice` resolved to {zipvoice.__file__}, not DhVaani's backend")


class _Runtime:
    def __init__(self, model, vocoder, tokenizer, fbank, device, sr, utils):
        self.model, self.vocoder, self.tokenizer = model, vocoder, tokenizer
        self.fbank, self.device, self.sr, self.utils = fbank, device, sr, utils


def load(hf_model_id: str, device: str):
    import json

    import safetensors.torch as st
    import torch
    from huggingface_hub import snapshot_download

    root = snapshot_download(hf_model_id or _REPO)
    _import_backend(root)
    from zipvoice.bin.infer_zipvoice import get_vocoder
    from zipvoice.models.zipvoice import ZipVoice
    from zipvoice.tokenizer.tokenizer import SimpleTokenizer
    from zipvoice.utils import infer as utils
    from zipvoice.utils.feature import VocosFbank

    with open(os.path.join(root, "model.json"), encoding="utf-8") as handle:
        cfg = json.load(handle)
    tokenizer = SimpleTokenizer(token_file=os.path.join(root, "tokens.txt"))
    model = ZipVoice(**cfg["model"], vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id)
    state = st.load_file(os.path.join(root, "model.safetensors"))
    state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    model.load_state_dict(state, strict=True)
    dev = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    vocoder = get_vocoder().to(dev).eval()
    return _Runtime(model, vocoder, tokenizer, VocosFbank(), dev,
                    int(cfg["feature"]["sampling_rate"]), utils)


def _load_wav(path, sr):
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1, keepdims=True).T.copy())
    if rate != sr:
        wav = AF.resample(wav, rate, sr)
    return wav[:, : int(_MAX_REF_SEC * sr)]


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages=None):
    import soundfile as sf
    import torch

    u = runtime.utils
    refs = []
    for voice in voice_ids:
        ref = _reference(voice)
        if ref is None:
            raise RuntimeError(f"DhVaani needs a reference clip; got {voice!r}")
        refs.append(ref)
    ref_texts = [_reference_text(r) for r in refs]
    if not all(ref_texts):
        raise RuntimeError("DhVaani needs the reference transcript (.txt sidecar)")

    feats, tokens, prompt_tokens = [], [], []
    with torch.inference_mode():
        for ref, ref_text, text in zip(refs, ref_texts, texts):
            wav = _load_wav(ref, runtime.sr)
            wav = u.remove_silence(wav, runtime.sr, only_edge=False, trail_sil=200)
            wav, _ = u.rms_norm(wav, _TARGET_RMS)
            feat = runtime.fbank.extract(wav, sampling_rate=runtime.sr) * _FEAT_SCALE
            feats.append(feat.to(runtime.device))
            ids = runtime.tokenizer.texts_to_token_ids([u.add_punctuation(text.strip())])[0]
            if not ids:
                raise RuntimeError(f"no in-vocabulary characters in {text!r}")
            tokens.append(ids)
            prompt_tokens.append(
                runtime.tokenizer.texts_to_token_ids([u.add_punctuation(ref_text)])[0])
        lens = torch.tensor([f.shape[0] for f in feats], device=runtime.device)
        prompt = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
        pred, pred_lens, _, _ = runtime.model.sample(
            tokens=tokens, prompt_tokens=prompt_tokens, prompt_features=prompt,
            prompt_features_lens=lens, speed=_SPEED, t_shift=_T_SHIFT,
            duration="predict", num_step=_NUM_STEP, guidance_scale=_GUIDANCE,
        )
        pred = pred.permute(0, 2, 1) / _FEAT_SCALE
        for i, path in enumerate(out_wavs):
            wav = runtime.vocoder.decode(pred[i][None, :, : int(pred_lens[i])]).squeeze(1)
            wav = wav.clamp(-1, 1).float().cpu()
            wav = u.remove_silence(wav, runtime.sr, only_edge=True, trail_sil=0)
            sf.write(path, wav.squeeze(0).numpy(), runtime.sr)
    return [runtime.sr] * len(out_wavs)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    return synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id])[0]
