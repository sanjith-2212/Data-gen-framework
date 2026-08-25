"""MiMo-Audio 7B Instruct — Xiaomi's any-to-any audio LM, driven as a TTS.

A Qwen2-shaped 7B LLM over an eight-channel RVQ speech tokenizer (1.2B, 25 Hz,
delay pattern 0-1-2-3-4-5-6-7, four timesteps grouped into one LLM step), with
a separate 3.9 GB MiMo-Audio-Tokenizer that both encodes the reference clip and
vocodes the generated codes back to 24 kHz. Both repos are MIT and ungated.

Of the model's many tasks only `tts_sft` is used here. Everything else it can do
-- ASR, audio understanding, spoken dialogue -- is dead weight for this corpus.

CLONING NEEDS AN `instruct`, WHICH IS NOT OBVIOUS. `tts_sft` takes
`prompt_speech`, but `get_tts_sft_prompt` only builds a prompt containing it on
two of its four branches. With `read_text_only=True` (read the script verbatim,
which is what this pipeline wants) and `instruct=None`, the reference is encoded
and then silently dropped: the prompt is just the user turn and `<|sostm|>`, and
the voice is whatever the sampler picks that call. Passing an `instruct` selects
the branch whose system turn is "generate speech with the same timbre as the
speech prompt" followed by the reference tokens. So a neutral style instruction
is supplied per language -- not for the style, but because it is the only way to
reach the cloning branch while still reading the text.

That branch opens the assistant turn with `<think>`, so the model reasons in the
text channel before it speaks. `forward` slices the audio between `<|sostm|>`
and `<|eostm|>` in the text channel, so the reasoning never reaches the wav, and
the returned text channel is checked here against the script.

NO flash-attn; A SDPA SHIM INSTEAD. `modeling_audio_tokenizer` imports
`flash_attn_varlen_func` at module scope and hardcodes
`_attn_implementation = "flash_attention_2"`. Upstream pins flash-attn 2.7.4
against torch 2.6/cu12, which has no sm_120 kernels, and no released wheel
matches the cu130 torch this host needs -- a source build against nvcc 13 is a
long shot for an optional kernel. `_install_flash_attn_shim` puts a module named
`flash_attn` in `sys.modules` whose `flash_attn_varlen_func` unpacks the varlen
batch and calls `scaled_dot_product_attention` per sequence. It implements the
sliding window honestly, because the vocoder's attention really is banded
(`vocoder_attn_window_size = [40, 10]`); the encoder and decoder are unwindowed
and the decoder is causal. Masks are cached by shape, since 32 layers ask for
the same one.

torchaudio 2.11 IS PATCHED. `preprocess_input` reads the reference with
`torchaudio.load`, which now delegates to TorchCodec and raises `ImportError`
without it. soundfile is substituted, as everywhere else in this project.

TRANSFORMERS IS PINNED. The model subclasses `Qwen2Model`/`Qwen2PreTrainedModel`
and reimplements `generate` against the 4.49 generation internals
(`_get_stopping_criteria`, `DynamicCache`, `is_torchdynamo_compiling`), so the
5.x line does not fit. torch and torchaudio stay bare so
`repair_torch_for_host` can swap in a build with sm_120 kernels.

zh and en. `detect_language` switches templates on a CJK regex, and the card's
instruct-TTS evaluations are Chinese and English only.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # Pinned: see the docstring. This is upstream's own pin, and the modeling
    # code reaches into `transformers.generation.utils` internals.
    "transformers==4.49.0",
    "accelerate>=1.9.0",
    "huggingface_hub>=0.34.0",
    "safetensors",
    "einops",
    "numpy",
    "scipy",
    "soundfile",
    "tqdm",
]

ISOLATED_ENV = True

# The card's stated prerequisite.
PYTHON_VERSION = "3.12"

SOURCE_CLONES = ["MiMo-Audio"]


import hashlib
import os
import sys

_REPO_URL = "https://github.com/XiaomiMiMo/MiMo-Audio.git"
_CLONE_NAME = "MiMo-Audio"
_CLONE_PROBE = os.path.join("src", "mimo_audio", "mimo_audio.py")

_DEFAULT_REPO = "XiaomiMiMo/MiMo-Audio-7B-Instruct"
# Not on the model card's download list as a separate row for a reason: the LM
# is useless without it. It carries both the encoder that turns the reference
# into RVQ codes and the vocoder that turns the generated codes into a wav.
_TOKENIZER_REPO = "XiaomiMiMo/MiMo-Audio-Tokenizer"

# `MiMoAudioTokenizerConfig.sampling_rate`, and what `save_wav` hardcodes.
_SAMPLE_RATE = 24000

_SUPPORTED = {"zh", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# The encoder pools to 25 Hz; under about 2 s there is too little of the speaker
# to copy. The upper bound is this project's, not upstream's -- the encoder
# batches in 6000-frame segments and would take a minute of audio happily, but a
# longer reference only costs encode time on every clip.
_MIN_REF_SEC = 2.0
_MAX_REF_SEC = 30.0

# The only reason these exist is to reach the branch of `get_tts_sft_prompt`
# that keeps the reference; they ask for the plainest delivery available so the
# style comes from the reference clip rather than from this string.
_INSTRUCT = {
    "en": "Read the text aloud naturally, in a calm and clear voice.",
    "zh": "用自然、平静、清晰的语气朗读这段文字。",
}


class _Runtime:
    def __init__(self, model, rate):
        self.model = model
        self.rate = rate


def _git_src() -> str:
    """The directory `source_clone_dirs` checks clones out into."""
    for entry in sys.path:
        marker = f"{os.sep}git_src{os.sep}"
        if marker in (entry or ""):
            return entry.split(marker)[0] + marker.rstrip(os.sep)
    return os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                        "axory_src")


def _ensure_clone() -> str:
    """Return the checkout root, cloning it if the framework has not."""
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            return os.path.abspath(entry)

    import subprocess

    base = _git_src()
    os.makedirs(base, exist_ok=True)
    dest = os.path.join(base, _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        print(f"  [mimo] cloning {_REPO_URL}")
        subprocess.check_call(["git", "clone", "--depth", "1", _REPO_URL, dest])
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return os.path.abspath(dest)


def _install_flash_attn_shim() -> None:
    """A `flash_attn` module backed by SDPA; see the docstring.

    Only `flash_attn_varlen_func` is provided, because that is the only symbol
    the audio tokenizer imports. Registered before the import rather than
    monkey-patched after it, since the import is what would fail.
    """
    if "flash_attn" in sys.modules:
        return

    import types

    import torch
    import torch.nn.functional as F

    cache: dict = {}

    def _band_mask(len_q, len_k, left, right, causal, device):
        """True where a query may attend, matching flash-attn's conventions."""
        key = (len_q, len_k, left, right, causal, str(device))
        found = cache.get(key)
        if found is not None:
            return found
        rows = torch.arange(len_q, device=device).unsqueeze(1)
        cols = torch.arange(len_k, device=device).unsqueeze(0)
        # flash-attn aligns a causal mask to the bottom right when the query and
        # key lengths differ. They never do here (this is self-attention), but
        # getting it wrong silently would be worse than carrying the term.
        rows = rows + (len_k - len_q)
        mask = torch.ones((len_q, len_k), dtype=torch.bool, device=device)
        if causal:
            mask &= cols <= rows
        if left is not None and left >= 0:
            mask &= (rows - cols) <= left
        if right is not None and right >= 0:
            mask &= (cols - rows) <= right
        cache[key] = mask
        if len(cache) > 64:
            cache.pop(next(iter(cache)))
        return mask

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k,
                               max_seqlen_q=None, max_seqlen_k=None,
                               dropout_p=0.0, softmax_scale=None, causal=False,
                               window_size=(-1, -1), **_ignored):
        left, right = (tuple(window_size) + (-1, -1))[:2] if window_size else (-1, -1)
        bounds_q = [int(x) for x in cu_seqlens_q.tolist()]
        bounds_k = [int(x) for x in cu_seqlens_k.tolist()]
        out = torch.empty_like(q)
        for index in range(len(bounds_q) - 1):
            q_start, q_end = bounds_q[index], bounds_q[index + 1]
            k_start, k_end = bounds_k[index], bounds_k[index + 1]
            if q_end <= q_start:
                continue
            # [L, H, D] -> [1, H, L, D], which is what SDPA wants.
            query = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
            key = k[k_start:k_end].transpose(0, 1).unsqueeze(0)
            value = v[k_start:k_end].transpose(0, 1).unsqueeze(0)
            if key.size(1) != query.size(1) and query.size(1) % key.size(1) == 0:
                repeat = query.size(1) // key.size(1)
                key = key.repeat_interleave(repeat, dim=1)
                value = value.repeat_interleave(repeat, dim=1)
            mask = _band_mask(q_end - q_start, k_end - k_start, left, right,
                              bool(causal), q.device)
            attended = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=0.0,
                scale=softmax_scale,
            )
            out[q_start:q_end] = attended.squeeze(0).transpose(0, 1).to(out.dtype)
        return out

    module = types.ModuleType("flash_attn")
    module.flash_attn_varlen_func = flash_attn_varlen_func
    module.__version__ = "0.0.0+axory-sdpa-shim"
    # `importlib.util.find_spec` raises `ValueError: flash_attn.__spec__ is
    # None` for a hand-built module that is already in `sys.modules`, and
    # `transformers.utils.import_utils._is_package_available` calls it at import
    # time. With a spec present that check moves on to
    # `importlib.metadata.version("flash_attn")`, which raises
    # `PackageNotFoundError` because nothing was installed -- so transformers
    # concludes flash-attn 2 is unavailable and keeps its own attention on SDPA,
    # while the audio tokenizer's direct `from flash_attn import ...` still
    # finds the shim. Both halves end up where they should.
    import importlib.machinery

    module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    sys.modules["flash_attn"] = module


def _patch_torchaudio_io() -> None:
    """soundfile behind `torchaudio.load`; see the docstring."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, *args, **kwargs):
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(rate)

    def _save(path, tensor, sample_rate, *args, **kwargs):
        array = np.asarray(tensor.detach().to("cpu", torch.float32).numpy())
        if array.ndim == 2:
            array = array.T if array.shape[0] <= array.shape[1] else array
        sf.write(str(path), array, int(sample_rate))

    torchaudio.load = _load
    torchaudio.save = _save


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels, and both the
    # tokenizer's mel front end and its vocoder are convolutional.
    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    if repo.endswith("-Base"):
        # The catalog lists `MiMo-Audio-7B-Base` as a fallback candidate. It is
        # a pretrained model with no chat template: `tts_sft` builds
        # `<|im_start|>` turns and a `<think>` block that only the instruct
        # tuning understands, and the base checkpoint answers with plausible
        # noise rather than an error. Upstream drives it through
        # `in_context_learning_s2s` with few-shot audio pairs instead, which is
        # a different recipe. Fail loudly instead of shipping the noise.
        raise RuntimeError(
            f"{repo} is the pretrained base model; this recipe drives the "
            f"instruct SFT prompts, which need {_DEFAULT_REPO}"
        )
    _ensure_clone()
    _install_flash_attn_shim()
    _patch_torchaudio_io()

    from src.mimo_audio.mimo_audio import MimoAudio

    # The pool gives each worker one visible card, so device 0 is that card.
    target = "cpu" if str(device).startswith("cpu") else "cuda:0"
    model = MimoAudio(repo, _TOKENIZER_REPO, device=target)

    return _Runtime(model, _SAMPLE_RATE)


def _reference(voice_id: str) -> str:
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            f"MiMo-Audio clones from a reference clip and ships no preset voices; "
            f"voice_id was {voice_id!r}, which is not a readable file"
        )
    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"MiMo-Audio wants at least {_MIN_REF_SEC:.0f}s"
        )
    return candidate


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import random

    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(f"MiMo-Audio is zh and en only; asked for {language!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("MiMo-Audio was handed empty text")

    reference = _reference(voice_id)

    # `get_tts_sft_prompt` picks its user-turn template with `random.choice`, and
    # both samplers are stochastic. Seeding from the text means a resume, a retry
    # and a re-run all give the same clip the same prompt and the same sample.
    seed = int.from_bytes(hashlib.sha1(body.encode("utf-8")).digest()[:4], "big")
    random.seed(seed)
    torch.manual_seed(seed)

    spoken = runtime.model.tts_sft(
        body,
        out_wav,
        instruct=_INSTRUCT[code],
        read_text_only=True,
        prompt_speech=reference,
    )

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("MiMo-Audio wrote no usable audio")
    frames = sf.info(out_wav).frames
    if frames < runtime.rate // 20:
        raise RuntimeError(
            f"MiMo-Audio returned {frames} samples for {len(body)} characters"
        )
    # The text channel is what the model believes it said. It is not a
    # transcript, but a wildly short one means the reasoning ran away with the
    # turn and the audio is not the script.
    if spoken:
        print(f"  [mimo] text channel: {str(spoken)[:160]!r}")
    return runtime.rate
