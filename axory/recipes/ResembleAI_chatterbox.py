"""Chatterbox — hand-written recipe, serving all three catalog rows.

`chatterbox-tts` ships three separate model classes and the generic tiers keep
inventing a fourth. The generated recipe tried
`ChatterboxMultilingualTTS.from_pretrained(t3_model=...)`, which is wrong in a
way no README would correct: `from_pretrained` here takes a *device* and
nothing else. There is no repo argument either — each class hardcodes its own
`REPO_ID` and downloads the five files it wants itself.

    chatterbox.tts.ChatterboxTTS               ResembleAI/chatterbox        (en)
    chatterbox.mtl_tts.ChatterboxMultilingualTTS  ResembleAI/chatterbox     (23)
    chatterbox.tts_turbo.ChatterboxTurboTTS    ResembleAI/chatterbox-turbo  (en)

Two of those share one Hub id, so the recipe cannot pick between them from
`hf_model_id` — it picks from `language` instead, and the catalog keeps the two
rows disjoint (the multilingual row does not claim `en`) so the choice is never
ambiguous in practice. The multilingual class is built lazily on the first
non-English request rather than at load, because the English rows never need it
and it is another 1-2 GB of VRAM.

The package pins `torch==2.6.0`, whose newest kernels are `sm_90`; on this
host's Blackwell cards that pin loads and then dies inside the first LSTM with
"no kernel image is available for execution on the device". `tts_env`
overrides it after installing — see `repair_torch_for_host` — and 2.11.0+cu128
runs it fine.

MULTILINGUAL V3 AND THE HINDI FINETUNE. The Hub repo now carries a V3
multilingual T3 (`t3_mtl23ls_v3.safetensors`) and a V3 decoder
(`s3gen_v3.safetensors`) next to the V2 files `chatterbox-tts` 0.1.7 hardcodes,
and Resemble publishes per-language V3 finetunes, among them
`ResembleAI/Chatterbox-Multilingual-hi` (`t3_hi.safetensors` + `s3gen_v3`, with
the same 2454-token multilingual vocabulary). Neither needs a newer package:
`_build_multilingual` assembles `ChatterboxMultilingualTTS` from the installed
classes with the chosen files, taking `ve.pt`, `conds.pt` and the tokenizer
table from the base repo, which is what the finetune's own loader notes say
the demo Space does.

    ResembleAI/chatterbox                   multilingual rows use V3 by default
                                            (AXORY_CHATTERBOX_MTL=v2 for legacy)
    ResembleAI/Chatterbox-Multilingual-hi   Hindi-only finetune; loaded as the
                                            primary model, no English model

Chatterbox watermarks its output with Perth. That is left in place: it is the
model's real behaviour, and clips that differ from what the model actually
emits would not be the artefact the dataset is supposed to contain.
"""
PIP_PACKAGES = ["chatterbox-tts"]

# The package pins transformers 4.46 and torch 2.6; the shared venv is on
# transformers 5.x for vLLM and SGLang and cannot host both.
ISOLATED_ENV = True

# `chatterbox-tts` publishes no wheel for 3.12 and its s3gen stack does not
# build there either.
PYTHON_VERSION = "3.10"

import os

import soundfile as sf

_TURBO_REPO = "ResembleAI/chatterbox-turbo"
_BASE_REPO = "ResembleAI/chatterbox"

# Single-language V3 finetunes: Hub id -> (language, T3 file). They share the
# base repo's voice encoder, built-in voice and tokenizer table.
_SINGLE_LANGUAGE = {
    "ResembleAI/Chatterbox-Multilingual-hi": ("hi", "t3_hi.safetensors"),
}

# Multilingual T3/S3Gen file pairs in the base repo.
_MTL_FILES = {
    "v2": ("t3_mtl23ls_v2.safetensors", "s3gen.pt"),
    "v3": ("t3_mtl23ls_v3.safetensors", "s3gen_v3.safetensors"),
}

# The recipe protocol's "caller did not say" values. None is a real language,
# and none is a path to reference audio.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    """The loaded English (or turbo) model, plus a lazily built multilingual one."""

    def __init__(self, device: str, primary, is_turbo: bool, only_language: str = ""):
        self.device = device
        self.primary = primary
        self.is_turbo = is_turbo
        # Set for a single-language finetune: `primary` is that multilingual-
        # class model and every request is spoken in this language.
        self.only_language = only_language
        self._multilingual = None

    def multilingual(self):
        if self._multilingual is None:
            version = (os.getenv("AXORY_CHATTERBOX_MTL") or "v3").strip().lower()
            t3_file, s3gen_file = _MTL_FILES.get(version, _MTL_FILES["v3"])
            print(f"  [chatterbox] loading the multilingual {version} checkpoint")
            self._multilingual = _build_multilingual(
                self.device, _BASE_REPO, t3_file, _BASE_REPO, s3gen_file
            )
        return self._multilingual

    @property
    def supported_languages(self) -> set:
        from chatterbox.mtl_tts import SUPPORTED_LANGUAGES

        return set(SUPPORTED_LANGUAGES)


def _fetch(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename=filename, token=os.getenv("HF_TOKEN"))


def _build_multilingual(device, t3_repo, t3_file, s3gen_repo, s3gen_file):
    """`ChatterboxMultilingualTTS.from_local`, with the T3 and S3Gen files chosen.

    Mirrors the installed class's own `from_local` step for step; the only
    difference is which two checkpoint files it reads.
    """
    import torch
    from safetensors.torch import load_file as load_safetensors
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.tokenizers import MTLTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals

    map_location = torch.device("cpu") if str(device) in ("cpu", "mps") else None

    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(_fetch(_BASE_REPO, "ve.pt"),
                                  map_location=map_location, weights_only=True))
    ve.to(device).eval()

    t3 = T3(T3Config.multilingual())
    t3_state = load_safetensors(_fetch(t3_repo, t3_file))
    if "model" in t3_state.keys():
        t3_state = t3_state["model"][0]
    t3.load_state_dict(t3_state)
    t3.to(device).eval()

    s3gen = S3Gen()
    s3gen_path = _fetch(s3gen_repo, s3gen_file)
    if s3gen_path.endswith(".safetensors"):
        s3gen_state = load_safetensors(s3gen_path)
    else:
        s3gen_state = torch.load(s3gen_path, map_location=map_location, weights_only=True)
    # The V3 safetensors export omits two non-persistent buffers of the S3
    # tokenizer (`_mel_filters`, `window`) that `S3Gen()` already computes in
    # its constructor; anything else missing is a real mismatch and raises.
    missing, unexpected = s3gen.load_state_dict(s3gen_state, strict=False)
    real = [k for k in missing if not k.startswith("tokenizer.")] + list(unexpected)
    if real:
        raise RuntimeError(f"{s3gen_file}: state_dict mismatch {real[:8]}")
    s3gen.to(device).eval()

    # Base repo's table, deliberately, even for a finetune that ships its own
    # identical copy: `Cangjie5_TC.json` has to sit in the same snapshot.
    _fetch(_BASE_REPO, "Cangjie5_TC.json")
    tokenizer = MTLTokenizer(_fetch(_BASE_REPO, "grapheme_mtl_merged_expanded_v1.json"))
    conds = Conditionals.load(_fetch(_BASE_REPO, "conds.pt"),
                              map_location=map_location).to(device)
    return ChatterboxMultilingualTTS(t3, s3gen, ve, tokenizer, device, conds=conds)


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    single = _SINGLE_LANGUAGE.get(hf_model_id.strip())
    if single is not None:
        language, t3_file = single
        model = _build_multilingual(device, hf_model_id.strip(), t3_file,
                                    hf_model_id.strip(), "s3gen_v3.safetensors")
        return _Runtime(device, model, False, only_language=language)

    is_turbo = hf_model_id.strip() == _TURBO_REPO
    if is_turbo:
        from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
    else:
        from chatterbox.tts import ChatterboxTTS as Model

    # `from_pretrained` wants a device string or torch.device and downloads its
    # own weights; the Hub id is not a parameter.
    return _Runtime(device, Model.from_pretrained(device), is_turbo)


def _reference(voice_id: str):
    """The reference clip path the model can clone from, or None."""
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    return candidate if os.path.isfile(candidate) else None


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    code = (language or "").strip().lower()
    if runtime.only_language:
        if code not in _UNSPECIFIED and code != runtime.only_language:
            raise RuntimeError(
                f"this Chatterbox finetune speaks only {runtime.only_language!r}, "
                f"not {language!r}"
            )
        reference = _reference(voice_id)
        kwargs = {} if reference is None else {"audio_prompt_path": reference}
        with torch.inference_mode():
            wave = runtime.primary.generate(text, runtime.only_language, **kwargs)
        samples = wave.squeeze(0).detach().float().cpu().numpy()
        if samples.size == 0:
            raise RuntimeError("Chatterbox produced an empty waveform")
        rate = int(runtime.primary.sr)
        sf.write(out_wav, samples, rate)
        return rate

    wants_multilingual = (
        not runtime.is_turbo
        and code not in _UNSPECIFIED
        and code != "en"
        and code in runtime.supported_languages
    )

    reference = _reference(voice_id)
    # Cloning is optional here — every class has a built-in default voice in
    # `conds.pt` — so a missing reference degrades to that rather than raising.
    kwargs = {} if reference is None else {"audio_prompt_path": reference}

    if wants_multilingual:
        model = runtime.multilingual()
        # The multilingual class takes the language as a positional argument
        # and has no default; passing it is what selects the tokenizer.
        args = (text, code)
    else:
        model = runtime.primary
        args = (text,)

    with torch.inference_mode():
        wave = model.generate(*args, **kwargs)

    samples = wave.squeeze(0).detach().float().cpu().numpy()
    if samples.size == 0:
        raise RuntimeError("Chatterbox produced an empty waveform")
    rate = int(model.sr)
    sf.write(out_wav, samples, rate)
    return rate
