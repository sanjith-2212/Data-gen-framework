"""Praxy Voice R6 — a LoRA adapter, so there is no model in the repo to load.

Five files, none of them a checkpoint: `lora_state.pt` is 4.7M trainable
parameters of rank-32 attention adapter, and `step_8000.ckpt` is the training
state it came from. The weights it adapts are `ResembleAI/chatterbox`, which the
repo names only in its `base_model:` front-matter. Every automated tier
therefore had nothing to build — `config.json` is a PEFT config, not a model
config — and the row's 45.3 hours were lost to the honest answer that this is
not a model.

It is fully documented, though, and unusually precisely: the model card names
the LoRA shape, the load call, the three sampling overrides and the text
preprocessing, and the paper behind it explains why each is needed. This recipe
is that card, made executable.

THE ADAPTER IS NOT ALWAYS ON. The card is explicit that for **Hindi** the LoRA
"actively regresses semantic accuracy" and Hindi should be spoken by the vanilla
base with the same voice-prompt recipe. Two models are not loaded for that:
a LoRA is additive, so `disable_adapter()` gives the untouched base back for the
duration of a call. Getting this backwards would quietly degrade a third of the
row rather than fail it, which is why it is keyed off the language code the
planner passes rather than off anything inferred from the text.

BUPS. Telugu and Tamil are romanised to ISO-15919 before tokenisation — that is
the adapter's training-time input format, not a nicety, and feeding it native
script gets an adapter driven off its own distribution. Hindi is *not*
romanised: it goes to the base model in Devanagari, which is what Chatterbox's
own multilingual tokeniser expects. So the language code selects the adapter and
the transliteration together, and they are always selected together.

`language_id="hi"` FOR ALL THREE. Chatterbox's roster is 23 languages and
neither Telugu nor Tamil is among them; the card uses Hindi as the phonetic
proxy and the adapter was trained against that choice. Passing `te` or `ta`
would raise before it did anything else.

NUMBERS ARE SPELLED OUT FIRST. Chatterbox's tokeniser fragments digit runs, and
a corpus drawn from news and Wikipedia is full of them. `indic-num2words` turns
each run into words in the *real* language — `te` for Telugu even though the
model is told `hi` — because that is a text transformation and has nothing to do
with the phonetic proxy.

A REFERENCE CLIP IS REQUIRED, and this is the one place the recipe cannot fully
honour the card, which asks for 8-11 s of same-language audio. This corpus's
reference clips average about five seconds. The clip is used regardless and the
shortfall noted here rather than silently substituting the base model's built-in
voice, which would put clips into the dataset under a speaker they are not.
Telugu and Tamil both have untranscribed reference audio in the MLAAD tiers, and
nothing here needs a transcript, so `needs_ref_text` stays off.

Chatterbox's Perth watermark is present, as it is on the other Chatterbox rows.
"""
# `chatterbox-tts` brings the base model and its whole pinned world;
# `indic-transliteration` is the ISO-15919 romaniser and `indic-num2words` the
# number speller, both named by the card's own install line.
PIP_PACKAGES = [
    "chatterbox-tts",
    "peft",
    "indic-transliteration",
    "indic-num2words",
    "soundfile",
    # Last, and ranged rather than bare, for two separate reasons.
    #
    # Ranged because `tts_env._satisfied` skips any bare name that is already
    # present at any version, and the wrong version is exactly the problem: the
    # venv comes out of the install with tokenizers 0.23.1 while the
    # transformers 5.2.0 that `chatterbox-tts` pins declares
    # `tokenizers<=0.23.0` and refuses to import at all — a hard
    # `ImportError` from `dependency_versions_check`, before any of this
    # recipe's code runs.
    #
    # Last because each entry is its own `pip install` and a later one can
    # pull the earlier one forward again; nothing after this line may depend
    # on tokenizers.
    "tokenizers<=0.23.0",
]

# Inherited from the Chatterbox recipe's constraints, which are the binding
# ones here: the package pins transformers 4.46 and torch 2.6, and the shared
# venv is on transformers 5.x for vLLM.
ISOLATED_ENV = True

# `chatterbox-tts` publishes no wheel for 3.12 and its s3gen stack does not
# build there either.
PYTHON_VERSION = "3.10"

# Nothing is imported from a checkout.
SOURCE_CLONES = []


import os
import re

_ADAPTER_REPO = "Praxel/praxy-voice-r6"
_ADAPTER_FILE = "lora_state.pt"

# The card's LoRA shape, which has to match training exactly or the state dict
# lands on differently-named modules and `strict=False` swallows it in silence.
_LORA_RANK = 32
_LORA_ALPHA = 64
_LORA_DROPOUT = 0.05
_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# "Config B" from the paper — the voice-prompt recovery sampling settings. These
# are part of the published recipe, not defaults worth tuning here.
_GENERATE_OVERRIDES = {"exaggeration": 0.7, "temperature": 0.6, "min_p": 0.1}

# Chatterbox has no Telugu or Tamil; Hindi is the phonetic proxy the adapter was
# trained against.
_PROXY_LANGUAGE = "hi"

# Languages the adapter improves, and the `indic_transliteration` script each is
# written in. Hindi is deliberately absent — see the docstring.
_ADAPTED = {"te": "TELUGU", "ta": "TAMIL"}

# Everything this row speaks, including the one that bypasses the adapter.
_SUPPORTED = set(_ADAPTED) | {"hi"}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

_DIGITS = re.compile(r"\d+")


class _Runtime:
    def __init__(self, model, generate_kwargs):
        self.model = model
        # `_GENERATE_OVERRIDES` filtered to what this build of `chatterbox-tts`
        # actually accepts; see `_supported_overrides`.
        self.generate_kwargs = generate_kwargs


def _supported_overrides(model) -> dict:
    """`_GENERATE_OVERRIDES`, minus anything this `generate` has no parameter for.

    `min_p` in particular is a recent addition to Chatterbox's sampler, and the
    package is pinned by nothing here — `tts_env` installs whatever is current.
    Passing an unknown keyword would be a `TypeError` on every clip; dropping
    one silently would ship 45 hours sampled differently from the published
    recipe. So the drop is loud, once, at load.
    """
    import inspect

    try:
        parameters = inspect.signature(model.generate).parameters
    except (TypeError, ValueError):
        return dict(_GENERATE_OVERRIDES)

    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(_GENERATE_OVERRIDES)

    kept, dropped = {}, []
    for name, value in _GENERATE_OVERRIDES.items():
        if name in parameters:
            kept[name] = value
        else:
            dropped.append(name)
    if dropped:
        print(
            "  [praxy] this chatterbox-tts build has no "
            f"{', '.join(dropped)} parameter; the published Config B sampling "
            "is only partly in effect"
        )
    return kept


def load(hf_model_id: str, device: str):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    torch.backends.mkldnn.enabled = False

    # `from_pretrained` takes a device and nothing else — no repo argument; the
    # class hardcodes `ResembleAI/chatterbox` and fetches its own files. The Hub
    # id this recipe was handed names the *adapter*, which is downloaded below.
    model = ChatterboxMultilingualTTS.from_pretrained(device)

    for parameter in model.t3.parameters():
        parameter.requires_grad_(False)

    model.t3 = get_peft_model(
        model.t3,
        LoraConfig(
            r=_LORA_RANK,
            lora_alpha=_LORA_ALPHA,
            target_modules=list(_LORA_TARGETS),
            lora_dropout=_LORA_DROPOUT,
            bias="none",
        ),
    )

    repo = (hf_model_id or "").strip() or _ADAPTER_REPO
    state = torch.load(
        hf_hub_download(
            repo, _ADAPTER_FILE,
            token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
        ),
        map_location=str(device),
        weights_only=True,
    )

    # `strict=False` because the file holds only the adapter's own tensors, and
    # `assign=True` because that is what the card's own snippet does. The pair
    # of them will also accept a state dict that matches *nothing*, so the
    # result is checked rather than trusted.
    result = model.t3.load_state_dict(state, strict=False, assign=True)
    loaded = len(state) - len(getattr(result, "unexpected_keys", ()) or ())
    if loaded <= 0:
        raise RuntimeError(
            f"none of {_ADAPTER_FILE}'s {len(state)} tensors matched a module in "
            "the LoRA-wrapped t3; the adapter shape and the base have diverged "
            "and the model would be silently unadapted"
        )
    model.t3.eval()

    return _Runtime(model, _supported_overrides(model))


def _reference(voice_id: str) -> str:
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "Praxy R6's recipe is voice-prompt recovery: the adapter was "
            "trained to be driven by a same-language reference clip, and "
            f"voice_id was {voice_id!r}, which is not a readable file"
        )
    return candidate


def _prepare_text(text: str, code: str) -> str:
    """Numbers spelled out, then ISO-15919 for the two adapted languages.

    Order matters: `num_to_word` emits native script, so it has to run before
    the romaniser rather than after it.
    """
    prepared = text
    try:
        from num_to_words import num_to_word

        prepared = _DIGITS.sub(
            lambda match: num_to_word(int(match.group(0)), code).replace(",", "").strip(),
            prepared,
        )
    except Exception as exc:  # noqa: BLE001 - see below
        # A number this speller cannot render is not worth losing the clip
        # over: Chatterbox will fragment the digits and the clip will read
        # slightly worse, which the validator cannot detect but a listener can.
        # Reported so a systematic failure is visible in the logs.
        print(f"  [praxy] number normalisation skipped for {code}: {exc}")

    if code in _ADAPTED:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate

        prepared = transliterate(
            prepared, getattr(sanscript, _ADAPTED[code]), sanscript.ISO
        )
    return prepared


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        # The probe's value. Telugu is what the adapter is best at and what the
        # row is mostly for, so an unspecified call exercises the adapted path
        # rather than the one that turns it off.
        code = "te"
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"Praxy R6 covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    reference = _reference(voice_id)
    prepared = _prepare_text(text, code)
    model = runtime.model

    with torch.inference_mode():
        if code in _ADAPTED:
            wave = model.generate(
                prepared, language_id=_PROXY_LANGUAGE,
                audio_prompt_path=reference, **runtime.generate_kwargs,
            )
        else:
            # Hindi: the base model, unadapted. See the docstring — the card is
            # explicit that the LoRA makes Hindi worse.
            with model.t3.disable_adapter():
                wave = model.generate(
                    prepared, language_id=_PROXY_LANGUAGE,
                    audio_prompt_path=reference, **runtime.generate_kwargs,
                )

    samples = wave.squeeze(0).detach().float().cpu().numpy()
    if samples.size == 0:
        raise RuntimeError("Praxy R6 produced an empty waveform")
    rate = int(model.sr)
    sf.write(out_wav, samples, rate)
    return rate
