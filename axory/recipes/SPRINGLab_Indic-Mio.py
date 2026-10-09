"""Indic-Mio (SPRING Lab, IIT Madras) — hand-written recipe.

A fine-tune of Aratako/MioTTS-0.6B (Qwen3-0.6B) on IndicTTS, Rasa and SYSPIN
covering all 22 scheduled Indian languages plus English. It is an LLM TTS: the
chat-templated text goes in, MioCodec *content* tokens (`<|s_N|>`, 25 Hz,
12,800-entry codebook) come out, and MioCodec turns them back into audio.

Speaker identity is not in the LM at all. MioCodec splits speech into content
tokens and a continuous *global embedding* (speaker, room, microphone); the
decoder takes both. So cloning is: encode the reference clip once for its
global embedding, decode the generated content tokens with it. That makes this
a `voice=clone` model whose reference transcript is never needed.

Codec: `Aratako/MioCodec-25Hz-44.1kHz-v2`, the default of the upstream
MioTTS-Inference server and the reason the card advertises 44 kHz output. The
44.1 kHz and 24 kHz codecs share the content codebook; the 44.1 kHz one is the
higher-fidelity decoder.

Text is passed as-is: upstream's `normalize_text` deletes every space, which is
right for Japanese and wrong for Hindi.

Batching is native: left-padded `generate` over the whole batch, then one
`decode_batch` with per-item global embeddings. Reference embeddings are cached
per path — the pipeline rotates through a fixed set of references, so after the
first few batches encoding costs nothing.
"""
PIP_PACKAGES = [
    # Listed together so uv resolves a matching CUDA build pair; left to a
    # dependency, torch arrived as cu130 next to a cu128 torchaudio.
    "torch",
    "torchaudio",
    "transformers>=4.51,<5",
    "accelerate",
    "soundfile",
    # MioCodec's own dependencies, then MioCodec itself --no-deps so it cannot
    # re-resolve torch. Bare URL: `_sanitize_pip_specs` splits `name @ url`.
    "jsonargparse[signatures]",
    "json5",
    "ruamel.yaml",
    "einops",
    "safetensors",
    "julius --no-deps",
    "git+https://github.com/Aratako/MioCodec --no-deps",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES: list = []

import os

_REPO = "SPRINGLab/Indic-Mio"
_CODEC = "Aratako/MioCodec-25Hz-44.1kHz-v2"
_N_CODES = 12800
# 25 tokens/s; clips are capped at 11 s upstream of us, so 16 s of headroom
# only matters for a runaway generation, which this bounds.
_MAX_NEW_TOKENS = 400
_TEMPERATURE = 0.8
_TOP_P = 0.95
_REPETITION_PENALTY = 1.05
MAX_BATCH = 32

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, tokenizer, codec, offset, device):
        self.model, self.tokenizer, self.codec = model, tokenizer, codec
        self.offset, self.device = offset, device
        self.embeddings = {}
        self.sample_rate = int(codec.config.sample_rate)


def load(hf_model_id: str, device: str):
    import torch
    from miocodec import MioCodecModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = hf_model_id or _REPO
    tokenizer = AutoTokenizer.from_pretrained(repo)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo, torch_dtype=torch.bfloat16
    ).to(device).eval()
    codec = MioCodecModel.from_pretrained(_CODEC).eval().to(device)
    offset = tokenizer.convert_tokens_to_ids("<|s_0|>")
    if not isinstance(offset, int) or offset == tokenizer.unk_token_id:
        offset = 151669  # documented on the model card
    return _Runtime(model, tokenizer, codec, offset, device)


def _embedding(runtime, voice_id):
    import torch
    from miocodec import load_audio

    path = (voice_id or "").strip()
    if not path or path.lower() in _UNSPECIFIED or not os.path.isfile(path):
        raise RuntimeError(
            f"Indic-Mio clones the speaker from a reference clip; got {voice_id!r}"
        )
    cached = runtime.embeddings.get(path)
    if cached is not None:
        return cached
    wave = load_audio(path, sample_rate=runtime.sample_rate).to(runtime.device)
    with torch.inference_mode():
        features = runtime.codec.encode(wave, return_content=False, return_global=True)
    emb = features.global_embedding.squeeze().float()
    runtime.embeddings[path] = emb
    return emb


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages=None):
    import soundfile as sf
    import torch

    embeddings = torch.stack([_embedding(runtime, v) for v in voice_ids])
    tok = runtime.tokenizer
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": t.strip()}],
                                tokenize=False, add_generation_prompt=True)
        for t in texts
    ]
    inputs = tok(prompts, return_tensors="pt", padding=True).to(runtime.device)
    with torch.inference_mode():
        output = runtime.model.generate(
            **inputs, max_new_tokens=_MAX_NEW_TOKENS, do_sample=True,
            temperature=_TEMPERATURE, top_p=_TOP_P,
            repetition_penalty=_REPETITION_PENALTY,
            pad_token_id=tok.pad_token_id,
        )
    generated = output[:, inputs["input_ids"].shape[1]:].tolist()
    codes_list = []
    for row in generated:
        codes = [t - runtime.offset for t in row if runtime.offset <= t < runtime.offset + _N_CODES]
        if len(codes) < 5:
            raise RuntimeError("Indic-Mio produced no speech tokens for an item")
        codes_list.append(codes)

    lengths = [len(c) for c in codes_list]
    batch = torch.zeros(len(codes_list), max(lengths), dtype=torch.long, device=runtime.device)
    for i, c in enumerate(codes_list):
        batch[i, : len(c)] = torch.tensor(c, device=runtime.device)
    with torch.inference_mode():
        audio, audio_lengths = runtime.codec.decode_batch(
            global_embeddings=embeddings,
            content_token_indices=batch,
            content_lengths=lengths,
        )
    for i, path in enumerate(out_wavs):
        n = int(audio_lengths[i])
        sf.write(path, audio[i, :n].float().cpu().numpy(), runtime.sample_rate)
    return [runtime.sample_rate] * len(out_wavs)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    return synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id])[0]
