"""Sooktam-2 (BharatGen) — hand-written recipe.

A multilingual Indic F5-TTS (v1 Base architecture) post-trained by BharatGen on
12 languages, Hindi first among them. What sets it apart from stock F5 is the
text side: instead of characters it uses BharatGen's "CLS" tokenisation —
`indic_unified_parser.wordparse` turns each Devanagari word into a sequence of
phone-like units (`k`, `aa`, `bh`, ...), after nasal normalisation — and its
543-token `vocab.txt` is over those units. Feeding it characters, as a stock
F5 would, produces fluent nonsense.

The repo ships its own trimmed `f5_tts` under `src/` (with
`infer/cls_tokenizer_v2.py`); that tree is put first on `sys.path`, so the
vendored tokenizer, configs and loader are the ones used. The stock `f5-tts`
wheel is installed only to bring in the dependency set.

Weights: `sooktam.safetensors` (1.3 GB, the EMA weights) rather than the 5.4 GB
training checkpoint the config names — same tensors, a quarter of the download.

Cloning-only; the reference transcript comes from the `.txt` sidecar. Batched
through one `CFM.sample`, with the same two batch fixes as the F5-Hindi recipe
(attention mask on, per-item text embedding) — see there for why.

License: BharatGen non-commercial.
"""
PIP_PACKAGES = ["f5-tts", "soundfile", "indic-unified-parser==1.0.6", "jieba", "pypinyin",
                "matplotlib", "pydub", "requests"]

ISOLATED_ENV = True
PYTHON_VERSION = "3.10"
SOURCE_CLONES: list = []

import os
import sys

_REPO = "bharatgenai/sooktam2"
_CKPT = "sooktam.safetensors"
_MODEL_CONFIG = "F5TTS_v1_Base"
_CLS_LANGUAGE = "hindi"
_NFE_STEP = 32
_CFG = 2.0
_SWAY = -1.0
MAX_BATCH = 16

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


# ---------------------------------------------------------------------------
# Shared F5 batch machinery (duplicated in the other F5-family recipes on
# purpose: recipes run in isolated venvs and cannot import each other).
# ---------------------------------------------------------------------------

def _reference(voice_id):
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    return candidate if os.path.isfile(candidate) else None


def _reference_text(path):
    sidecar = os.path.splitext(path)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def _load_ref_audio(path, target_sr, target_rms=0.1, max_sec=12.0):
    """Mono, resampled, RMS-normalised reference, trimmed to `max_sec`.

    Returns (tensor[1, samples], rms_scale) where rms_scale is applied back to
    the output so the generated loudness follows the reference, as upstream does.
    """
    import soundfile as sf
    import torch
    import torchaudio

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(data.mean(axis=1)).unsqueeze(0)
    if sr != target_sr:
        audio = torchaudio.functional.resample(audio, sr, target_sr)
    audio = audio[:, : int(max_sec * target_sr)]
    rms = torch.sqrt(torch.mean(torch.square(audio))).item()
    if rms < target_rms and rms > 0:
        audio = audio * target_rms / rms
    return audio, rms


def _punctuate(ref_text):
    """Upstream appends a space/full stop so the prompt ends on a boundary."""
    ref_text = ref_text.strip()
    if not ref_text.endswith((". ", "। ", "? ", "! ")):
        ref_text = ref_text.rstrip() + ("। " if any("ऀ" <= c <= "ॿ" for c in ref_text) else ". ")
    return ref_text


def _f5_batch(model, vocoder, refs, ref_texts, gen_texts, *, tokens_fn, hop, sr,
              nfe_step=_NFE_STEP, cfg=_CFG, sway=_SWAY, speed=1.0, target_rms=0.1):
    """One CFM.sample over B prompts. Returns a list of float32 numpy waves.

    `tokens_fn(list[str]) -> list[list[str]]` converts full texts (ref + gen)
    into the token lists `model.sample` expects (`list_str_to_idx` is applied
    inside the model via its vocab map).
    """
    import numpy as np
    import torch

    device = next(model.parameters()).device
    audios, rms_list, ref_lens, durations, full_texts = [], [], [], [], []
    for ref, ref_text, gen_text in zip(refs, ref_texts, gen_texts):
        audio, rms = _load_ref_audio(ref, sr, target_rms)
        ref_text = _punctuate(ref_text)
        ref_frames = audio.shape[-1] // hop
        # Upstream duration estimate: scale the prompt's frames by the byte
        # length ratio of the texts. UTF-8 bytes overcount Devanagari equally on
        # both sides, so the ratio is still sound.
        ref_bytes = max(1, len(ref_text.encode("utf-8")))
        gen_bytes = len(gen_text.encode("utf-8"))
        duration = ref_frames + int(ref_frames / ref_bytes * gen_bytes / speed)
        audios.append(audio.squeeze(0))
        rms_list.append(rms)
        ref_lens.append(ref_frames)
        durations.append(duration)
        full_texts.append(ref_text + gen_text)

    # Mel per item, then pad the mels — what upstream's eval_infer_batch does.
    # Computing one mel over zero-padded audio instead leaves the shorter
    # prompts with a tail of log-floor frames the cond mask only partly hides.
    with torch.inference_mode():
        mels = [model.mel_spec(a.unsqueeze(0).to(device)).squeeze(0).permute(1, 0) for a in audios]
    ref_lens = [m.shape[0] for m in mels]
    durations = [max(d, rl + 1) for d, rl in zip(durations, ref_lens)]
    cond = torch.nn.utils.rnn.pad_sequence(mels, batch_first=True, padding_value=0.0)
    lens = torch.tensor(ref_lens, device=device, dtype=torch.long)
    duration = torch.tensor(durations, device=device, dtype=torch.long)

    with torch.inference_mode():
        generated, _ = model.sample(
            cond=cond,
            text=tokens_fn(full_texts),
            duration=duration,
            lens=lens,
            steps=nfe_step,
            cfg_strength=cfg,
            sway_sampling_coef=sway,
        )
        generated = generated.to(torch.float32)
        waves = []
        for i in range(generated.shape[0]):
            mel = generated[i, ref_lens[i]: durations[i], :].unsqueeze(0).permute(0, 2, 1)
            wave = vocoder.decode(mel).squeeze().float().cpu()
            if rms_list[i] < target_rms and rms_list[i] > 0:
                wave = wave * rms_list[i] / target_rms
            waves.append(wave.numpy().astype(np.float32))
    return waves


def _per_item_text_embed(model):
    """Make the DiT's text embedding see each batch item at its own length.

    The text branch's ConvNeXt-V2 blocks end in GRN, which normalises over the
    whole time axis. In a padded batch the positions past an item's duration
    become non-zero after the first block (biases), so every later block's GRN
    statistics for the *shorter* items include padding — the text/frame
    alignment shifts, and the clip speaks words of its own reference
    transcript. Unbatched inference never pads, which is why it is fine.
    Computing the embedding per item and zero-padding afterwards restores the
    single-clip behaviour exactly; it runs once per `sample()` (cached), so the
    cost is negligible.
    """
    import torch

    embed = model.transformer.text_embed
    if getattr(embed, "_axory_per_item", False):
        return
    original = embed.forward

    def forward(text, seq_len, drop_text=False, **kwargs):
        # Older f5_tts trees (Sooktam's vendored copy) pass an int length and
        # mask padding themselves; only the per-sample-length path needs this.
        if not torch.is_tensor(seq_len) or text.shape[0] == 1:
            return original(text, seq_len, drop_text=drop_text, **kwargs)
        lengths = [int(n) for n in seq_len.tolist()]
        width = max(lengths)
        parts = []
        for i, n in enumerate(lengths):
            one = original(text[i:i + 1], n, drop_text=drop_text, **kwargs)
            parts.append(torch.nn.functional.pad(one, (0, 0, 0, width - one.shape[1])))
        return torch.cat(parts, dim=0)

    embed.forward = forward
    embed._axory_per_item = True


def _fast_masked_sdpa():
    """Let SDPA see the key-padding mask un-expanded.

    The F5 attention processor expands the (b, n) padding mask to a full
    (b, heads, n, n) boolean tensor, which pushes SDPA onto its slow math
    kernel. Collapsing the expanded view back to (b, 1, 1, n) — an exact
    broadcast of the same mask — lets the memory-efficient kernel run it.
    """
    import types

    import torch
    import torch.nn.functional as F
    from f5_tts.model import modules

    if getattr(modules, "_axory_sdpa", False):
        return
    original = F.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is not None and attn_mask.dim() == 4 and attn_mask.stride(1) == 0:
            attn_mask = attn_mask[:, :1, :1, :]
            if attn_mask.dtype == torch.bool:
                attn_mask = attn_mask.to(query.dtype).log()  # True->0, False->-inf
        return original(query, key, value, attn_mask, *args, **kwargs)

    # A private copy of the namespace, so only this module's calls change.
    namespace = types.SimpleNamespace(**{k: getattr(F, k) for k in dir(F) if not k.startswith("__")})
    namespace.scaled_dot_product_attention = sdpa
    modules.F = namespace
    modules._axory_sdpa = True


def _masked_input_embed(model):
    """Give the vendored (older) DiT's input embedding the padding mask.

    Newer f5_tts passes the per-item mask into `ConvPositionEmbedding`; this
    tree does not. In a padded batch the ODE writes non-zero values into the
    frames past each item's duration, and the two kernel-31 convs then leak
    them ~30 frames back into the end of the clip — the last word or two of a
    batched clip came out truncated or garbled. Masking before and inside the
    convs, exactly as upstream now does, restores the single-clip behaviour.
    """
    import torch

    transformer = model.transformer
    embed = transformer.input_embed
    if getattr(embed, "_axory_masked", False):
        return
    tr_forward, ie_forward = transformer.forward, embed.forward

    def transformer_forward(*args, **kwargs):
        embed._axory_mask = kwargs.get("mask")
        try:
            return tr_forward(*args, **kwargs)
        finally:
            embed._axory_mask = None

    def embed_forward(x, cond, text_embed, drop_audio_cond=False, **kwargs):
        mask = getattr(embed, "_axory_mask", None)
        if mask is None or kwargs:
            return ie_forward(x, cond, text_embed, drop_audio_cond=drop_audio_cond, **kwargs)
        if drop_audio_cond:
            cond = torch.zeros_like(cond)
        h = embed.proj(torch.cat((x, cond, text_embed), dim=-1))
        h = h.masked_fill(~mask.unsqueeze(-1), 0.0)
        return embed.conv_pos_embed(h, mask=mask) + h

    transformer.forward = transformer_forward
    embed.forward = embed_forward
    embed._axory_masked = True


# ---------------------------------------------------------------------------
# Model-specific
# ---------------------------------------------------------------------------

class _Runtime:
    def __init__(self, model, vocoder, sr, hop, tokenize):
        self.model, self.vocoder, self.sr, self.hop = model, vocoder, sr, hop
        self.tokenize = tokenize


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    torch.backends.mkldnn.enabled = False
    repo = hf_model_id or _REPO
    root = snapshot_download(
        repo, allow_patterns=["src/**", "vocab.txt", "config.json", _CKPT],
    )
    vendored = os.path.join(root, "src")
    # The vendored package must shadow the stock wheel; drop anything already
    # imported from the wheel (nothing should be, but be certain).
    for name in [m for m in sys.modules if m == "f5_tts" or m.startswith("f5_tts.")]:
        del sys.modules[name]
    if vendored not in sys.path:
        sys.path.insert(0, vendored)

    from omegaconf import OmegaConf
    from f5_tts.infer.cls_tokenizer_v2 import cls_tokenize_text
    from f5_tts.infer.utils_infer import load_model, load_vocoder
    from f5_tts.model import DiT

    cfg = OmegaConf.load(os.path.join(vendored, "f5_tts", "configs", f"{_MODEL_CONFIG}.yaml"))
    arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
    arch["attn_mask_enabled"] = True  # batch padding; see the F5-Hindi recipe
    mel = cfg.model.mel_spec
    vocoder = load_vocoder(vocoder_name=mel.mel_spec_type, device=device)
    model = load_model(DiT, arch, os.path.join(root, _CKPT), mel_spec_type=mel.mel_spec_type,
                       vocab_file=os.path.join(root, "vocab.txt"), device=device)
    _per_item_text_embed(model)
    _masked_input_embed(model)
    _fast_masked_sdpa()

    def tokenize(texts):
        return [cls_tokenize_text(t, _CLS_LANGUAGE) for t in texts]

    return _Runtime(model, vocoder, int(mel.target_sample_rate), int(mel.hop_length), tokenize)


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages=None):
    import soundfile as sf

    refs = []
    for voice in voice_ids:
        ref = _reference(voice)
        if ref is None:
            raise RuntimeError(f"Sooktam-2 needs a reference clip; got {voice!r}")
        refs.append(ref)
    ref_texts = [_reference_text(r) for r in refs]
    if not all(ref_texts):
        raise RuntimeError("Sooktam-2 needs the reference transcript (.txt sidecar)")
    waves = _f5_batch(runtime.model, runtime.vocoder, refs, ref_texts, list(texts),
                      tokens_fn=runtime.tokenize, hop=runtime.hop, sr=runtime.sr)
    for wave, path in zip(waves, out_wavs):
        sf.write(path, wave, runtime.sr)
    return [runtime.sr] * len(out_wavs)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    return synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id])[0]
