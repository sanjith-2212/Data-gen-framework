"""LLaSA — hand-written recipe. 30.0 hours, Chinese and English.

LLaSA is a Llama fine-tuned to emit XCodec2 acoustic tokens as ordinary text
tokens (`<|s_1234|>`), so the language model half needs nothing but
`AutoModelForCausalLM`; all the difficulty is in the codec.

The solver failed here with `No module named 'torchao.dtypes.nf4tensor'`, which
is three levels removed from anything LLaSA does. `xcodec2` imports
`torchtune.modules.RotaryPositionalEmbeddings` — one rotary-embedding class out
of an entire fine-tuning library — and importing `torchtune` at all runs its
`__init__`, which reaches `torchao.dtypes.nf4tensor`, a path recent torchao
moved. `_shim_torchtune` below loads the single file that class lives in and
registers it as `torchtune.modules`, so the package's `__init__` never runs.

`xcodec2` also pins `torch==2.5.0`, `torchaudio==2.5.0` and `numpy>=2.0.2`.
Torch 2.5 has no sm_120 kernels, so on this host that pin is not a preference,
it is a non-starter — hence the `--no-deps` suffix on the requirement and the
hand-written dependency list beside it. What xcodec2 actually imports at
runtime is torch, torchaudio, numpy, einops, transformers,
vector-quantize-pytorch and that one torchtune class.

Cloning works by prefilling the assistant turn with the reference clip's own
codec tokens and concatenating the reference transcript in front of the target
text, so the model continues one speaker's utterance rather than starting a new
one. That needs a transcript; without one the prefix tokens and the text
disagree and the model tends to re-speak the reference. `axory.refspeakers`
leaves the transcript in a `.txt` sidecar, and this recipe falls back to plain
text-to-speech — a random voice, but a correct one — when there is none, since
LLaSA is perfectly usable that way.

Everything runs at 16 kHz: that is XCodec2's rate, not a choice.

BATCHING. The LM half is a plain decoder-only `generate`, so `synthesize_batch`
pads the prompts LEFT and runs them together; the codec decode stays a loop,
because each sequence emits a different number of codes and XCodec2 takes one
at a time. Left padding is not optional here — right-padded prompts would put
the pad run between the reference prefix and the first generated token, and the
model would continue from padding instead of from the voice.

One thing is lost. The single-clip path seeds the sampler from a hash of its
own text, so a clip regenerated after a crash comes back bit-identical. A batch
has one sampler, so it is seeded from all of its texts together: still
deterministic, but determined by the batch a clip landed in rather than by the
clip. Nothing downstream depends on the audio being reproducible — the ledger
skips clips that already exist rather than re-deriving them — so this is a
documented trade, not a silent one.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — xcodec2's pins cannot share the shared venv.
    SOURCE_CLONES: empty; nothing here is a git checkout.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "transformers",
    "numpy",
    "soundfile",
    "einops",
    "safetensors",
    "huggingface-hub",
    # xcodec2's own pin, and it matters: `vector_quantize_pytorch` renamed
    # constructor arguments after this release.
    "vector-quantize-pytorch==1.17.8",
    # Imported for one class, and never through its own `__init__` — see
    # `_shim_torchtune`. Present so the file is on disk to be loaded.
    "torchtune",
    # See the module docstring: the pins in this package's metadata would
    # replace this env's Blackwell-capable torch with 2.5.0.
    "xcodec2==0.1.5 --no-deps",
]

ISOLATED_ENV = True
SOURCE_CLONES = []

import hashlib
import importlib.util
import os
import re
import sys
import threading
import types

_CODEC_REPO = "HKUSTAudio/xcodec2"
# Named explicitly rather than snapshotted: the repo also ships a 6 GB Lightning
# `ckpt/` and a duplicate `pytorch_model.bin` of the same weights.
_CODEC_WEIGHTS = "model.safetensors"
_SAMPLE_RATE = 16000
_LANGUAGES = {"zh", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# XCodec2 was trained at 16 kHz on clips of a few seconds; a long reference
# costs prefix tokens out of the LM's context for no gain in similarity.
_MAX_REFERENCE_SECONDS = 15.0
# The pipeline's clips average five seconds and cap at eleven. At XCodec2's 50
# tokens per second that is ~550 tokens, and the prompt and reference prefix
# take the rest of the 2048 the model was trained with.
_MAX_NEW_TOKENS = 2048

_SPEECH_TOKEN = re.compile(r"<\|s_(\d+)\|>")

# Ceiling for `synthesize_batch`, and the top of the smoke ladder. The
# generation budget is 2048 tokens and the batch runs until its *last* sequence
# stops, so the KV cache is sized for the worst case: ~130 kB per token for this
# 3B, i.e. ~8 GB of cache at 32, which fits. Measured cloned on one card: RTF
# 2.32 at batch 1, 8.20 at 4, 12.2 at 8, 20.4 at 16.
MAX_BATCH = 32

_IMPORT_LOCK = threading.Lock()


def _shim_torchtune() -> None:
    """Expose `torchtune.modules.RotaryPositionalEmbeddings` without torchtune.

    Loading `torchtune/modules/position_embeddings.py` as a standalone module
    and publishing it under the package name skips `torchtune/__init__.py`,
    which is the only thing that wants torchao. The file itself imports nothing
    but torch, so this is a narrower dependency, not a reimplementation — the
    weights are pre-trained and the rotary embedding has to be bit-identical.
    """
    if "torchtune.modules" in sys.modules:
        return
    # `find_spec` on the top-level name locates the package without executing
    # its `__init__`.
    spec = importlib.util.find_spec("torchtune")
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    if not locations:
        raise RuntimeError("torchtune is installed but has no package directory")
    source = os.path.join(locations[0], "modules", "position_embeddings.py")
    if not os.path.isfile(source):
        raise RuntimeError(
            f"this torchtune has no {source}; xcodec2 needs "
            "RotaryPositionalEmbeddings from it"
        )

    package = types.ModuleType("torchtune")
    package.__path__ = locations
    child_spec = importlib.util.spec_from_file_location(
        "torchtune.modules", source
    )
    child = importlib.util.module_from_spec(child_spec)
    # Registered before execution so a self-reference during import resolves.
    sys.modules["torchtune"] = package
    sys.modules["torchtune.modules"] = child
    package.modules = child
    child_spec.loader.exec_module(child)
    if not hasattr(child, "RotaryPositionalEmbeddings"):
        raise RuntimeError(
            "torchtune's position_embeddings module has no "
            "RotaryPositionalEmbeddings"
        )


def _load_codec(modeling, token):
    """Build XCodec2 by hand, because it cannot survive a meta-device init.

    `XCodec2Model.from_pretrained` is off the table on current transformers,
    which instantiates every model inside `with torch.device("meta")`. Two
    things in this architecture refuse to be built there:

      * `__init__` calls `Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")`
        for `self.semantic_model`, and a nested `from_pretrained` under a meta
        context is now a hard error ("You are using `from_pretrained` with a
        meta device context manager").
      * `vector_quantize_pytorch`'s `FSQ.__init__` does
        `self._levels.prod().item()`, and `.item()` on a meta tensor raises.

    So the model is constructed on a real device and the checkpoint is applied
    with `load_state_dict`. That is what `from_pretrained` would have done
    anyway; only the empty-shell optimisation is lost, and this is a 1.5 GB
    model loaded once per worker.

    The nested `from_pretrained` is still patched out, for a different reason:
    it downloads 2.3 GB of w2v-BERT weights that are immediately overwritten.
    All 773 `semantic_model.*` tensors live in the XCodec2 checkpoint, so a
    config-only shell is numerically identical. `output_hidden_states=True` is
    carried across because the forward pass reads `hidden_states[16]`.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, Wav2Vec2BertModel

    semantic_config = AutoConfig.from_pretrained(
        "facebook/w2v-bert-2.0", output_hidden_states=True, token=token
    )

    class _ConfigOnly(Wav2Vec2BertModel):
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return Wav2Vec2BertModel(semantic_config)

    config = modeling.XCodec2Model.config_class.from_pretrained(
        _CODEC_REPO, token=token
    )
    original = modeling.Wav2Vec2BertModel
    modeling.Wav2Vec2BertModel = _ConfigOnly
    try:
        codec = modeling.XCodec2Model(config)
    finally:
        modeling.Wav2Vec2BertModel = original

    weights = hf_hub_download(_CODEC_REPO, _CODEC_WEIGHTS, token=token)
    state = _remap_snakebeta(load_file(weights))
    # Strict on purpose. Everything the module declares — including the
    # alias-free resampler's filter windows — is in the checkpoint, so a
    # mismatch here means the pairing has drifted and the codec would be
    # running on partly random weights.
    codec.load_state_dict(state, strict=True)
    return codec


def _remap_snakebeta(state: dict) -> dict:
    """Rename `SnakeBeta`'s magnitude parameter to what this release calls it.

    The checkpoint stores it as `<...>.act.beta`; xcodec2 0.1.5 declares it as
    `self.bias` (`activations.py`: `beta = self.bias.unsqueeze(0)...`). Exactly
    36 keys are affected, all in `CodecEnc`, and the two sets line up one to
    one.

    Worth spelling out because the failure is silent: `from_pretrained` treats
    the 36 as missing, leaves them at their `torch.zeros` init, and — with
    `alpha_logscale=True` — that makes `beta = exp(0) = 1` for every channel
    instead of the trained value. The reference encoder still produces
    plausible tokens, so nothing raises; the speaker prompt is just quietly
    wrong. Loading strictly after the rename is what turns that into an error.
    """
    renamed = {}
    for key, value in state.items():
        if key.endswith(".act.beta"):
            key = key[: -len("beta")] + "bias"
        renamed[key] = value
    return renamed


class _Runtime:
    def __init__(self, model, tokenizer, codec, device):
        self.model = model
        self.tokenizer = tokenizer
        self.codec = codec
        self.device = device
        self.lock = threading.Lock()
        self.speech_end_id = tokenizer.convert_tokens_to_ids(
            "<|SPEECH_GENERATION_END|>"
        )
        # Reference clips repeat across a whole (model, language) block; the
        # codec pass over one is cheap but not free.
        self.prefixes: dict = {}


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    target = torch.device(str(device) if str(device).startswith("cuda") else "cpu")

    with _IMPORT_LOCK:
        _shim_torchtune()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # Imported as a module, not a symbol: `_load_codec` has to rebind a
        # name inside it before the constructor runs.
        import xcodec2.modeling_xcodec2 as xcodec_modeling

    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, token=token)
    if tokenizer.pad_token_id is None:
        # Needed to pad a batch at all; the attention mask is what keeps the
        # padding out of the forward pass, so reusing EOS is safe.
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        dtype=torch.bfloat16 if target.type == "cuda" else torch.float32,
        token=token,
    )
    model.eval().to(target)

    codec = _load_codec(xcodec_modeling, token)
    # Left in float32: it is 300 MB either way, and the vocoder is the part
    # whose numerical slop you hear.
    codec.eval().to(target)

    return _Runtime(model, tokenizer, codec, target)


def _speech_ids_to_tokens(ids) -> list[str]:
    return [f"<|s_{int(i)}|>" for i in ids]


def _tokens_to_speech_ids(decoded: str) -> list[int]:
    """Pull the `<|s_N|>` codes out of a decoded assistant turn.

    Scanning one string rather than matching token by token, because
    `batch_decode` on a 1-D tensor is not the per-token iteration upstream's
    example assumes: current transformers reads that tensor as a single
    sequence and returns one joined string. Searching the text works either
    way, and the codes are unambiguous enough that a regex over them is safe.
    """
    return [int(n) for n in _SPEECH_TOKEN.findall(decoded)]


def _reference_prefix(runtime, reference: str) -> list[str]:
    """The reference clip's own codec tokens, as `<|s_N|>` strings."""
    import torch
    import torchaudio

    cached = runtime.prefixes.get(reference)
    if cached is not None:
        return cached

    wav, rate = torchaudio.load(reference)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if rate != _SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, rate, _SAMPLE_RATE)
    limit = int(_MAX_REFERENCE_SECONDS * _SAMPLE_RATE)
    if wav.shape[-1] > limit:
        wav = wav[..., :limit]

    with torch.no_grad():
        codes = runtime.codec.encode_code(input_waveform=wav.to(runtime.device))
    prefix = _speech_ids_to_tokens(codes[0, 0, :].tolist())
    runtime.prefixes[reference] = prefix
    return prefix


def _check_language(language: str) -> None:
    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"LLaSA speaks {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )


def _reference_for(voice_id: str):
    """(clip path or "", its transcript or "")."""
    reference = str(voice_id or "")
    if reference in _UNSPECIFIED or not os.path.isfile(reference):
        return "", ""
    sidecar = os.path.splitext(reference)[0] + ".txt"
    if not os.path.isfile(sidecar):
        return reference, ""
    with open(sidecar, "r", encoding="utf-8") as handle:
        return reference, handle.read().strip()


def _chat_string(runtime, text: str, prompt_text: str, prefix: list) -> str:
    """The templated prompt, as text so a batch of them can be padded together."""
    # The transcript joins the target text so the model reads one continuous
    # utterance; the prefix tokens are what actually carry the voice.
    spoken = f"{prompt_text} {text}".strip() if prompt_text else text
    formatted = f"<|TEXT_UNDERSTANDING_START|>{spoken}<|TEXT_UNDERSTANDING_END|>"
    chat = [
        {"role": "user", "content": "Convert the text to speech:" + formatted},
        {"role": "assistant",
         "content": "<|SPEECH_GENERATION_START|>" + "".join(prefix)},
    ]
    return runtime.tokenizer.apply_chat_template(
        chat, tokenize=False, continue_final_message=True
    )


def _decode_clip(runtime, codes_row, prompt_len: int, prefix: list, out_wav: str):
    """One generated row -> one file. Raises if it carries no new speech."""
    import torch
    import torchaudio

    # Keep the reference prefix in the decoded span: those tokens are part of
    # the utterance the model just continued, and XCodec2 reconstructs a cleaner
    # join from the whole sequence than from the tail alone. `prompt_len` is the
    # padded prompt width, which is the same for every row in the batch.
    generated = codes_row[prompt_len - len(prefix):]
    speech_ids = _tokens_to_speech_ids(
        # `skip_special_tokens` drops the trailing generation-end marker and any
        # right padding a shorter sequence in the batch was filled with; the
        # `<|s_N|>` codes are ordinary added tokens and survive.
        runtime.tokenizer.decode(generated, skip_special_tokens=True)
    )
    if len(speech_ids) <= len(prefix):
        raise RuntimeError(
            "LLaSA emitted no speech tokens beyond the reference prefix "
            f"({len(speech_ids)} total, {len(prefix)} prefix)"
        )

    codes = torch.tensor(speech_ids, device=runtime.device)
    codes = codes.unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        wav = runtime.codec.decode_code(codes)

    audio = wav[0, 0, :].detach().float().cpu().unsqueeze(0)
    if prefix:
        # Trim the reconstructed reference back off: 50 tokens per second at
        # 16 kHz is 320 samples each.
        audio = audio[:, len(prefix) * (_SAMPLE_RATE // 50):]
    if audio.shape[-1] == 0:
        raise RuntimeError("LLaSA produced an empty waveform after trimming")
    torchaudio.save(out_wav, audio, _SAMPLE_RATE)


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    """Generate every text in one padded batch; decode the codes one by one.

    A row that came back without speech costs its own clip and nothing else.
    Only a call in which no row produced audio raises, which keeps `synthesize`
    — this function with a list of one — throwing on failure as before.
    """
    import torch

    for language in languages:
        _check_language(language)

    prompts, prefixes = [], []
    with runtime.lock:
        for text, voice_id in zip(texts, voice_ids):
            reference, prompt_text = _reference_for(voice_id)
            prefix = _reference_prefix(runtime, reference) if reference else []
            prefixes.append(prefix)
            prompts.append(_chat_string(runtime, text, prompt_text, prefix))

        # One sampler for the batch, so one seed derived from all of it; see the
        # module docstring.
        digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
        torch.manual_seed(int(digest[:16], 16) % (2 ** 31 - 1))

        pad_id = (runtime.tokenizer.pad_token_id
                  if runtime.tokenizer.pad_token_id is not None
                  else runtime.tokenizer.eos_token_id)
        inputs = runtime.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            # The chat template already emitted whatever prefix the model wants.
            add_special_tokens=False,
        ).to(runtime.device)

        with torch.no_grad():
            outputs = runtime.model.generate(
                **inputs,
                max_new_tokens=_MAX_NEW_TOKENS,
                eos_token_id=runtime.speech_end_id,
                pad_token_id=pad_id,
                do_sample=True,
                top_p=1.0,
                temperature=0.8,
            )

        prompt_len = int(inputs["input_ids"].shape[1])
        rates = [None] * len(texts)
        first_error = ""
        for index, out_wav in enumerate(out_wavs):
            try:
                _decode_clip(runtime, outputs[index], prompt_len,
                             prefixes[index], out_wav)
                rates[index] = _SAMPLE_RATE
            except Exception as exc:
                first_error = first_error or f"{type(exc).__name__}: {exc}"

    if not any(rates):
        raise RuntimeError(first_error or "LLaSA produced no audio")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    return _run(runtime, [text], [out_wav], [voice_id], [language])[0]


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    texts = list(texts)
    return _run(runtime, texts, list(out_wavs),
                list(voice_ids or ["default"] * len(texts)),
                list(languages or ["Auto"] * len(texts)))
