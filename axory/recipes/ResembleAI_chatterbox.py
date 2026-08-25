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

# The recipe protocol's "caller did not say" values. None is a real language,
# and none is a path to reference audio.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    """The loaded English (or turbo) model, plus a lazily built multilingual one."""

    def __init__(self, device: str, primary, is_turbo: bool):
        self.device = device
        self.primary = primary
        self.is_turbo = is_turbo
        self._multilingual = None

    def multilingual(self):
        if self._multilingual is None:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            print("  [chatterbox] loading the multilingual checkpoint")
            self._multilingual = ChatterboxMultilingualTTS.from_pretrained(self.device)
        return self._multilingual

    @property
    def supported_languages(self) -> set:
        from chatterbox.mtl_tts import SUPPORTED_LANGUAGES

        return set(SUPPORTED_LANGUAGES)


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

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
