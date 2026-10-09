"""IndicF5 (AI4Bharat) — hand-written recipe.

A multilingual Indic F5-TTS (11 languages incl. Hindi) in the F5 *Base*
configuration (dim 1024, depth 22, pre-v1 architecture), trained on IndicTTS,
LIMMITS and IndicVoices-R. The Hub repo ships a trust_remote_code wrapper
around a vendored pre-v1 f5_tts tree whose `forward` is per-clip only (and
torch.compiles both nets). We instead build the same DiT from the stock
`f5-tts` package's `F5TTS_Base.yaml` (text_mask_padding False, pe_attn_head 1 —
exactly the pre-v1 layout) and load the repo's `model.safetensors`, whose
keys carry the wrapper's `ema_model._orig_mod.` / `vocoder._orig_mod.`
prefixes. The vocoder is the stock Vocos mel-24kHz, as upstream.

Tokenisation: the repo's `checkpoints/vocab.txt` with the "custom" per-code-
point tokenizer (upstream's convert_char_to_pinyin leaves Indic text as code
points).

Cloning-only: the reference clip *and its transcript* (.txt sidecar) are the
prompt. Batching: one `CFM.sample` over the whole batch (see `_f5_batch`),
with the attention-mask and per-item text-embedding fixes the SPRINGLab
F5-Hindi recipe documents.
"""
PIP_PACKAGES = ["f5-tts", "soundfile"]

ISOLATED_ENV = True
PYTHON_VERSION = "3.10"
SOURCE_CLONES: list = []

import os

_REPO = "ai4bharat/IndicF5"
_CKPT = "model.safetensors"
_VOCAB = "checkpoints/vocab.txt"
_MODEL_CONFIG = "F5TTS_Base"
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
              nfe_step=_NFE_STEP, cfg=_CFG, sway=_SWAY, speed=1.0, target_rms=0.1, autocast=False):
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

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        generated, _ = model.sample(
            cond=cond,
            text=tokens_fn(full_texts),
            duration=duration,
            lens=lens,
            steps=nfe_step,
            cfg_strength=cfg,
            sway_sampling_coef=sway,
        )
    with torch.inference_mode():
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


# ---------------------------------------------------------------------------
# Model-specific
# ---------------------------------------------------------------------------

class _Runtime:
    def __init__(self, model, vocoder, sr, hop):
        self.model, self.vocoder, self.sr, self.hop = model, vocoder, sr, hop
        self.autocast = os.environ.get("AX_AC", "1") == "1" and next(model.parameters()).is_cuda


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import hf_hub_download
    from importlib.resources import files
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from f5_tts.infer.utils_infer import load_vocoder
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer

    torch.backends.mkldnn.enabled = False
    repo = hf_model_id or _REPO
    ckpt = hf_hub_download(repo, _CKPT)
    vocab = hf_hub_download(repo, _VOCAB)

    cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{_MODEL_CONFIG}.yaml")))
    arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
    # Needed for padded batches (see the SPRINGLab F5-Hindi recipe).
    arch["attn_mask_enabled"] = True
    mel = cfg.model.mel_spec
    vocab_char_map, vocab_size = get_tokenizer(vocab, "custom")
    model = CFM(
        transformer=DiT(**arch, text_num_embeds=vocab_size, mel_dim=int(mel.n_mel_channels)),
        mel_spec_kwargs=dict(
            n_fft=int(mel.n_fft), hop_length=int(mel.hop_length), win_length=int(mel.win_length),
            n_mel_channels=int(mel.n_mel_channels), target_sample_rate=int(mel.target_sample_rate),
            mel_spec_type=mel.mel_spec_type,
        ),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_char_map,
    )
    prefix = "ema_model._orig_mod."
    state = {k[len(prefix):]: v for k, v in load_file(ckpt).items() if k.startswith(prefix)}
    for key in ("initted", "step", "mel_spec.mel_stft.mel_scale.fb",
                "mel_spec.mel_stft.spectrogram.window"):
        state.pop(key, None)
    model.load_state_dict(state)
    del state
    # fp32 on purpose: in fp16 this checkpoint overflows (clipped noise out),
    # and bf16 breaks the ODE time grid. TF32 matmuls keep it fast.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = model.to(device=device, dtype=torch.float32).eval()
    vocoder = load_vocoder(vocoder_name=mel.mel_spec_type, device=device)
    _per_item_text_embed(model)
    _fast_masked_sdpa()
    return _Runtime(model, vocoder, int(mel.target_sample_rate), int(mel.hop_length))


def _tokens(texts):
    return [list(t) for t in texts]


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages=None):
    import soundfile as sf

    refs = []
    for voice in voice_ids:
        ref = _reference(voice)
        if ref is None:
            raise RuntimeError(f"IndicF5 needs a reference clip; got {voice!r}")
        refs.append(ref)
    ref_texts = [_reference_text(r) for r in refs]
    if not all(ref_texts):
        raise RuntimeError("IndicF5 needs the reference transcript (.txt sidecar)")
    waves = _f5_batch(runtime.model, runtime.vocoder, refs, ref_texts, list(texts),
                      tokens_fn=_tokens, hop=runtime.hop, sr=runtime.sr,
                      autocast=runtime.autocast)
    for wave, path in zip(waves, out_wavs):
        sf.write(path, wave, runtime.sr)
    return [runtime.sr] * len(out_wavs)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    return synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id])[0]
