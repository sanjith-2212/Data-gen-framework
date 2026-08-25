"""VITA-Audio — hand-written recipe. 15.8 hours, Chinese and English.

WHICH CHECKPOINT. The catalog lists Plus-Vanilla first and Boost second; this
recipe takes Boost, and the alias table points Plus-Vanilla at it. The two are
the same 7B Qwen2.5 backbone with the same MTP audio head, but they differ in
how the *user's* audio is tokenised: Plus-Vanilla is `sensevoice_glm4voice`,
which encodes input speech with SenseVoice as a contiguous feature stream, while
Boost is plain `glm4voice`, discrete both ways. That matters here because the
only reason this pipeline ever hands the model audio is to clone a voice, and
the cloning prompt goes in as *discrete* tokens in the system message
(`Your Voice: <|begin_of_audio|>…<|end_of_audio|>`). Boost supports that
directly; Plus-Vanilla's contiguous path would need the SenseVoice encoder and
`add_audio_input_contiguous` for no gain. Boost is also the checkpoint upstream
benchmarks TTS on.

THE THREE-PART MODEL. Nothing in the VITA-Audio repo is a vocoder. The
checkpoint emits GLM-4-Voice speech tokens — `<|audio_0|>` … `<|audio_16383|>`,
12.5 per second — and turning those into a waveform needs two more downloads
that the model card does not mention and the config does not reference:

    THUDM/glm-4-voice-tokenizer  1.5 GB  Whisper-VQ encoder, for the prompt clip
    THUDM/glm-4-voice-decoder    0.5 GB  CosyVoice flow + HiFT, for the output

and the code that drives them lives in a git *submodule of a submodule*
(`VITA-Audio/third_party/GLM-4-Voice/third_party/Matcha-TTS`). `_source_root`
clones with `--recurse-submodules` for that reason; a plain `--depth 1` clone
leaves both `third_party` directories empty and the failure surfaces four
imports later as `No module named 'matcha'`.

WHY `.cache/model_src`. Upstream's own driver puts three directories on
`sys.path` — the GLM-4-Voice root, `GLM-4-Voice/cosyvoice/`, and the Matcha-TTS
root — and between them they publish `utils`, `llm`, `flow`, `tools`, `data`,
`configs`, `bin`, `cli` and `transformer` as importable top-level names. Handed
to `source_clone_dirs()` that would poison every other recipe sharing the
worker's path, which is exactly what `.cache/model_src` exists to prevent: the
clone lives outside `git_src`, and only `_prime_path` — called from `load` —
puts it anywhere.

THE OUTPUT IS A CHAT TURN, NOT A WAVEFORM. `run_infer` asks the model
"Convert the text to speech.\\n<text>" as a user turn and the model answers with
an interleaved text-and-audio stream; the audio is whatever generated ids land
at or above the `<|audio_0|>` offset. So a refusal, a chatty preamble, or a
model that simply answers the question instead of reading it out all produce
either no audio tokens at all or audio of the wrong words. The first is raised
here; the second is caught downstream by `axory.audio.validate` against the
transcript, which is the main reason that check exists.

`max_new_tokens` is sized from the text rather than left at upstream's 8192.
At 12.5 audio tokens a second, 8192 is ten minutes of generation for a clip that
should be five seconds, and a model that never emits its stop token would hold a
worker for all of it.

WHY THE PINS. `modeling_qwen2.py` in the checkpoint declares
`transformers_version 4.49.0` and imports `ALL_ATTENTION_FUNCTIONS`,
`FlashAttentionKwargs` and `AttentionMaskConverter`; `speech_tokenizer/` is a
vendored fork of transformers' own Whisper from around 4.44 and imports
`add_start_docstrings_to_model_forward` and `replace_return_docstrings`, both of
which transformers 5 removed. 4.51.3 satisfies all of it and is the version
already proven in the CosyVoice env. `diffusers==0.29.0` is there for the same
reason it is in the CosyVoice recipe — `matcha`'s transformer imports
`LoRACompatibleLinear` from `diffusers.models.lora`, which 0.30 deleted.

`attn_implementation` is `sdpa`, not upstream's `flash_attention_2`:
flash-attn has no wheel for this torch and building it in every isolated env
costs twenty minutes and 8 GB of RAM, and the custom modeling file routes
through `ALL_ATTENTION_FUNCTIONS`, so sdpa is a supported path rather than a
substitution.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "soundfile",
    "librosa",
    "einops",
    "inflect",
    "tqdm",
    "rich",
    "omegaconf",
    "hydra-core",
    "lightning",
    "hyperpyyaml",
    "conformer",
    "accelerate",
    # `matcha/utils/utils.py` imports gdown, matplotlib and wget at module
    # scope, and `matcha/hifigan/xutils.py` imports matplotlib again; nothing
    # here plots or downloads a checkpoint, the imports are simply
    # unconditional. This pinned Matcha-TTS revision is older than the one
    # CosyVoice vendors, which is why the three are needed here and not there.
    "gdown",
    "matplotlib",
    "wget",
    # See "WHY THE PINS" above — both are load-bearing.
    "diffusers==0.29.0",
    "transformers==4.51.3",
]

ISOLATED_ENV = True

# The clone is deliberately outside `git_src`; see "WHY `.cache/model_src`".
SOURCE_CLONES = []

import hashlib
import os
import subprocess
import sys
import threading

_REPO_URL = "https://github.com/VITA-MLLM/VITA-Audio.git"
_CLONE_NAME = "VITA-Audio"
# Present only when the nested submodules came down too, which is the whole
# point of checking for it rather than for the clone root.
_MARKER = os.path.join("third_party", "GLM-4-Voice", "third_party",
                       "Matcha-TTS", "matcha", "__init__.py")

_ENCODER_REPO = "THUDM/glm-4-voice-tokenizer"
_DECODER_REPO = "THUDM/glm-4-voice-decoder"

# Every top-level name the three vendored roots publish. Dropped from
# `sys.modules` before the paths go on, so a name another recipe imported first
# in this interpreter cannot win.
_SHADOWED = ("cosyvoice", "matcha", "speech_tokenizer", "flow_inference",
             "audio_process", "vita_audio", "evaluation", "tools", "configs",
             "data", "scripts", "web", "bin", "cli", "dataset", "flow",
             "hifigan", "llm", "transformer", "utils", "third_party")

# GLM-4-Voice speech tokens: 12.5 a second, and the decoder writes 22.05 kHz.
_TOKEN_RATE = 12.5
_SAMPLE_RATE = 22050
# Flow-matching steps in the decoder. Upstream's non-streaming default; the
# streaming demo drops to 1 and sounds it.
_DECODE_STEPS = 10

# Budget for `max_new_tokens`; see "THE OUTPUT IS A CHAT TURN". The
# seconds-per-word figure is `axory.audio.expected_speech_sec`'s, restated
# because this recipe runs in its own interpreter. The `+ 256` covers the
# interleaved text stream and the turn scaffolding.
_SEC_PER_WORD = 0.40
_SEC_PER_CJK_CHAR = 0.22
_BUDGET_FACTOR = 2.5
_BUDGET_HEADROOM_TOKENS = 256
_BUDGET_FLOOR_TOKENS = 512

_LANGUAGES = {"zh", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Ceiling for `synthesize_batch`. Held below the ladder's top rung: this is a 7B
# whose MTP head keeps a hidden-state tensor per predict layer alongside the KV
# cache, and every sequence in the batch runs until the *last* one stops.
MAX_BATCH = 8

_TTS_INSTRUCTION = "Convert the text to speech.\n"

# Serialises the `sys.path` mutation and the imports that depend on it.
_IMPORT_LOCK = threading.Lock()


class _Runtime:
    def __init__(self, model, tokenizer, audio_tokenizer, audio_offset):
        self.model = model
        self.tokenizer = tokenizer
        self.audio_tokenizer = audio_tokenizer
        self.audio_offset = audio_offset
        # A worker reuses a handful of reference clips across thousands of
        # requests, and encoding one is a full Whisper forward pass.
        self.prompt_tokens: dict = {}
        self.lock = threading.Lock()


def _clone_parent() -> str:
    """`.cache/model_src`, beside the solver's caches but not on its path."""
    here = os.path.dirname(os.path.abspath(__file__))
    # Two levels up from either `.cache/tts_recipes/` or `axory/recipes/`.
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", "model_src")


def _source_root() -> str:
    parent = _clone_parent()
    candidates = [
        os.path.join(parent, _CLONE_NAME),
        # Where the solver's own git fallback would have put it.
        os.path.join(os.path.dirname(parent), "git_src", _CLONE_NAME),
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, _MARKER)):
            return path

    target = candidates[0]
    if os.path.isdir(target):
        # A clone without the nested submodules; repair it rather than
        # re-download 65 MB.
        subprocess.run(
            ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
            cwd=target, check=True, capture_output=True, text=True,
        )
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--recurse-submodules",
             "--shallow-submodules", _REPO_URL, target],
            check=True, capture_output=True, text=True,
        )
    if not os.path.isfile(os.path.join(target, _MARKER)):
        raise RuntimeError(
            f"cloned {_REPO_URL} but {_MARKER} is missing; the nested "
            "Matcha-TTS submodule did not come down")
    return target


def _prime_path(root: str) -> None:
    glm = os.path.join(root, "third_party", "GLM-4-Voice")
    wanted = [
        root,
        glm,
        os.path.join(glm, "cosyvoice"),
        os.path.join(glm, "third_party", "Matcha-TTS"),
    ]
    if all(path in sys.path for path in wanted):
        return
    for name in _SHADOWED:
        existing = sys.modules.get(name)
        if existing is None:
            continue
        origin = getattr(existing, "__file__", "") or ""
        if not origin.startswith(root):
            del sys.modules[name]
    for path in reversed(wanted):
        if path not in sys.path:
            sys.path.insert(0, path)


def _glm4voice_tokenizer_class(root: str):
    """`GLM4VoiceTokenizer`, without executing `vita_audio/__init__.py`.

    The documented entry point is `vita_audio.tokenizer.get_audio_tokenizer`,
    and importing it costs the entire training stack: `vita_audio/__init__.py`
    does `from .data import *`, which reaches `datasets`, deepspeed and
    Megatron four imports later. None of that is on the inference path — the
    class this needs is a hundred lines wrapping a Whisper encoder and a
    CosyVoice decoder — so the package is registered as a namespace with the
    right `__path__` and only the one submodule is executed. Its own
    `from .constants import …` then resolves normally.
    """
    import importlib
    import types

    cached = sys.modules.get("vita_audio.tokenizer_glm4voice")
    if cached is None:
        package = sys.modules.get("vita_audio")
        if package is None or not getattr(package, "__axory_stub__", False):
            package = types.ModuleType("vita_audio")
            package.__path__ = [os.path.join(root, "vita_audio")]
            package.__axory_stub__ = True
            sys.modules["vita_audio"] = package
        cached = importlib.import_module("vita_audio.tokenizer_glm4voice")
    return cached.GLM4VoiceTokenizer


def _patch_stream_offsets(model) -> None:
    """Make the MTP heads' attention mask agree with their own KV cache.

    `Qwen2MTPForCausalLM` runs two streams over one `DynamicCache`. The main
    model owns layers 0-27 and the ten MTP heads own layers 28-37, and the two
    streams advance at different rates: a Boost round is one main token
    followed by ten MTP tokens, so by the time MTP head 0 is asked for its
    second batch its own layer holds 98 keys while layer 0 holds 112.

    Upstream's `mtp_forward` hands the inner `Qwen2Model` a 2-D mask sliced to
    the *new* tokens only (`self.attention_mask[:, num_seen + mtp_idx + 1:]`),
    and a `cache_position` that `generate` computed for the main stream. Both
    are wrong for the MTP layer, and `_update_causal_mask` believes them:
    `target_length` comes straight from `attention_mask.shape[-1]`, so it
    builds a `[1, 1, 14, 14]` mask for a `[1, 28, 14, 112]` attention and SDPA
    raises "The expanded size of the tensor (112) must match the existing size
    (14)".

    It never surfaces upstream because every VITA-Audio entry point loads with
    `attn_implementation="flash_attention_2"`, and that branch of
    `_update_causal_mask` returns `None` for an all-ones mask — FA2 then infers
    a bottom-right causal mask from the shapes and is right by accident. We do
    not use FA2: it needs a from-source build here (no sm_120 wheels), and one
    hour of nvcc per worker to paper over a mask bug is a bad trade.

    So the mask and the position are recomputed at the single point both
    streams pass through, from the cache that will actually be attended to.
    `layer_idxs` names that layer — `[28 + mtp_idx]` for a head, `0..27` for
    the main model — and is the only reason this can be fixed in one place.

    The rebuilt mask is all ones, which is exact for one sequence at a time and
    wrong for a padded batch; `synthesize` sends exactly one.
    """
    import torch

    inner = model.model
    original = inner.forward

    def forward(*args, **kwargs):
        if args:
            raise TypeError(
                "VITA-Audio's Qwen2Model is called with keywords only; a "
                "positional call means upstream changed and this patch is "
                "reading the wrong argument")
        embeds = kwargs.get("inputs_embeds")
        ids = kwargs.get("input_ids")
        anchor = embeds if embeds is not None else ids
        cache = kwargs.get("past_key_values")
        layer_idxs = kwargs.get("layer_idxs") or [0]
        seen = cache.get_seq_length(layer_idxs[0]) if cache is not None else 0
        width = int(seen) + anchor.shape[1]

        kwargs["cache_position"] = torch.arange(
            int(seen), width, device=anchor.device)
        mask = kwargs.get("attention_mask")
        if mask is not None:
            kwargs["attention_mask"] = torch.ones(
                (mask.shape[0], width), dtype=mask.dtype, device=anchor.device)
        return original(**kwargs)

    inner.forward = forward


def _snapshot(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _rank(device: str) -> int:
    """The GPU ordinal `GLM4VoiceTokenizer` wants, which is not a device string.

    It takes `rank` and builds `f"cuda:{rank}"` itself, and treats `None` as
    "run the Whisper encoder and the flow decoder on CPU" — which works and is
    roughly fifty times slower.
    """
    text = str(device)
    if not text.startswith("cuda"):
        raise RuntimeError(f"VITA-Audio needs a CUDA device; got {device!r}")
    _, _, ordinal = text.partition(":")
    return int(ordinal) if ordinal.isdigit() else 0


def _token_budget(text: str) -> int:
    def is_cjk(char: str) -> bool:
        point = ord(char)
        return 0x3040 <= point <= 0x9FFF or 0xAC00 <= point <= 0xD7AF

    cjk = sum(1 for ch in text if is_cjk(ch))
    words = sum(
        1 for word in text.split()
        if any(ch.isalnum() for ch in word) and not any(is_cjk(ch) for ch in word)
    )
    seconds = cjk * _SEC_PER_CJK_CHAR + words * _SEC_PER_WORD
    tokens = int(seconds * _BUDGET_FACTOR * _TOKEN_RATE) + _BUDGET_HEADROOM_TOKENS
    return max(_BUDGET_FLOOR_TOKENS, tokens)


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    rank = _rank(device)

    with _IMPORT_LOCK:
        root = _source_root()
        _prime_path(root)

        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  GenerationConfig)
        from evaluation.get_chat_template import qwen2_chat_template

        tokenizer_class = _glm4voice_tokenizer_class(root)

        snapshot = _snapshot(hf_model_id)
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, trust_remote_code=True, chat_template=qwen2_chat_template)
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, trust_remote_code=True, device_map=str(device),
            torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        ).eval()
        _patch_stream_offsets(model)

        model.generation_config = GenerationConfig.from_pretrained(
            snapshot, trust_remote_code=True)
        model.generation_config.use_cache = True
        model.generation_config.do_sample = True
        model.generation_config.pad_token_id = tokenizer.pad_token_id

        audio_tokenizer = tokenizer_class(
            _snapshot(_ENCODER_REPO), flow_path=_snapshot(_DECODER_REPO),
            rank=rank,
        )
        # Loaded eagerly: it is two more checkpoints off the Hub and a broken
        # download should fail here, where the pool can retire the instance,
        # rather than after the first clip's worth of GPU time.
        audio_tokenizer.load_model()

    offset = tokenizer.convert_tokens_to_ids("<|audio_0|>")
    if offset is None or offset < 0:
        raise RuntimeError(
            f"{hf_model_id} has no <|audio_0|> token; it is not a VITA-Audio "
            "checkpoint this recipe can drive")
    return _Runtime(model, tokenizer, audio_tokenizer, int(offset))


def _prompt_tokens(runtime, voice_id: str) -> str:
    """The reference clip as `<|audio_N|>` text, or "" when there is no clip."""
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return ""
    if not os.path.isfile(candidate):
        return ""
    cached = runtime.prompt_tokens.get(candidate)
    if cached is None:
        ids = runtime.audio_tokenizer.encode(candidate)
        if not len(ids):
            raise RuntimeError(f"the reference clip {candidate} encoded to nothing")
        cached = "".join(f"<|audio_{int(i)}|>" for i in ids)
        runtime.prompt_tokens[candidate] = cached
    return cached


def _prompt_ids(runtime, text: str, voice_id: str, language: str) -> list:
    """The chat prompt for one request, as token ids."""
    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"VITA-Audio has no support for language {code!r}; the checkpoint "
            "is Chinese and English only")

    prompt = _prompt_tokens(runtime, voice_id)
    if not prompt:
        raise RuntimeError(
            "VITA-Audio speaks in a cloned voice; voice_id was "
            f"{voice_id!r}, which is not a readable file")

    messages = [
        {"role": "system",
         "content": f"Your Voice: <|begin_of_audio|>{prompt}<|end_of_audio|>\n"},
        {"role": "user", "content": _TTS_INSTRUCTION + text},
    ]
    return runtime.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True)


def _write_clip(runtime, row, prompt_len: int, out_wav: str) -> None:
    """One generated row -> one file."""
    import soundfile as sf

    # The answer is an interleaved text/audio stream; everything at or above the
    # `<|audio_0|>` id is speech, everything below it is the model narrating.
    # Only the generated span is read — the prompt carries the reference clip's
    # tokens, which are in the same range.
    offset = runtime.audio_offset
    audio_tokens = [
        int(token) - offset for token in row[prompt_len:].tolist()
        if token >= offset
    ]
    if not audio_tokens:
        raise RuntimeError(
            "VITA-Audio answered with no audio tokens; it treated the "
            "prompt as a question rather than a script")

    speech = runtime.audio_tokenizer.decode(
        audio_tokens, option_steps=_DECODE_STEPS)
    samples = speech.squeeze().float().cpu().numpy()
    if samples.size == 0:
        raise RuntimeError("VITA-Audio produced an empty waveform")
    sf.write(out_wav, samples, _SAMPLE_RATE)


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    """Generate every prompt in one left-padded batch, decode one at a time.

    Left padding, and an explicit attention mask, because the prompts differ in
    length by however much their reference clips differ: a right-padded prompt
    would put the pad run between the voice tokens and the first generated
    token. The GLM-4-Voice decoder is a separate model that takes one token
    sequence, so it stays a loop.

    A row that came back with no speech tokens costs its own clip; only a call
    where nothing was written raises, which keeps `synthesize` throwing.
    """
    import torch

    prompts = [
        _prompt_ids(runtime, text, voice_id, language)
        for text, voice_id, language in zip(texts, voice_ids, languages)
    ]
    width = max(len(ids) for ids in prompts)
    pad_id = runtime.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = runtime.tokenizer.eos_token_id
    device = runtime.model.device
    input_ids = torch.tensor(
        [[pad_id] * (width - len(ids)) + list(ids) for ids in prompts],
        dtype=torch.long, device=device,
    )
    attention_mask = torch.tensor(
        [[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts],
        dtype=torch.long, device=device,
    )

    digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
    rates = [None] * len(texts)
    first_error = ""
    with runtime.lock:
        # One sampler for the batch, so one seed derived from all of it. The
        # single-clip path reduces to exactly the old per-text seed.
        torch.manual_seed(int(digest[:16], 16) % (2**31 - 1))
        with torch.inference_mode():
            outputs = runtime.model.generate(
                input_ids,
                attention_mask=attention_mask,
                # One budget for the batch, so it is the longest text's: a
                # shorter one would truncate every clip above it.
                max_new_tokens=max(_token_budget(text) for text in texts),
            )

        for index, out_wav in enumerate(out_wavs):
            try:
                _write_clip(runtime, outputs[index], width, out_wav)
                rates[index] = _SAMPLE_RATE
            except Exception as exc:
                first_error = first_error or f"{type(exc).__name__}: {exc}"

    if not any(rates):
        raise RuntimeError(first_error or "VITA-Audio produced no audio")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    return _run(runtime, [text], [out_wav], [voice_id], [language])[0]


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    texts = list(texts)
    return _run(runtime, texts, list(out_wavs),
                list(voice_ids or ["default"] * len(texts)),
                list(languages or ["Auto"] * len(texts)))
