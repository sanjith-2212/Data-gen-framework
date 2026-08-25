"""Qwen3-TTS 12 Hz — hand-written recipe. 71.0 hours across both sizes.

One file for all four released checkpoints, wired up through `ALIASES`:
`1.7B-CustomVoice`, `0.6B-CustomVoice`, `1.7B-Base` and `0.6B-Base`. They share
a package, a class and a tokenizer; what differs is which `generate_*` method
the checkpoint will accept, and `config.tts_model_type` says which — `load()`
reads it off the loaded model rather than guessing from the Hub id, because the
id is only a naming convention and the config is the thing the package
validates against.

Why this replaces what the solver produced. The 1.7B attempt died on
`cannot import name 'Qwen3TTSForConditionalGeneration' from 'qwen_tts'`: the
class exists, but in `qwen_tts.core.models.modeling_qwen3_tts`, and the
package's `__init__` deliberately exports only the two wrappers
(`Qwen3TTSModel`, `Qwen3TTSTokenizer`). The 0.6B attempt died on
`FlashAttention2 has been toggled on, but ... flash_attn seems to be not
installed` — nobody asked for FA2, the *checkpoint config* did:
`Qwen3TTSForConditionalGeneration.from_pretrained` has an explicit hotfix that
copies `config._attn_implementation` into the kwarg when the caller passes
none, so the published config's `flash_attention_2` becomes a hard requirement
unless the caller overrides it. Both models declare `_supports_sdpa = True`, so
this recipe passes `attn_implementation="sdpa"` and skips the twenty-minute
`flash-attn` build entirely.

`qwen-tts` pins `transformers==4.57.3` and `accelerate==1.12.0`, which is what
makes this `ISOLATED_ENV`. It also depends on `gradio`, `sox` and
`onnxruntime`; none of the three is imported on the path this recipe takes
(`gradio` only in `qwen_tts.cli.demo`, the other two only in the 25 Hz
tokenizer, and every released checkpoint here is 12 Hz), so they cost disk and
nothing else. Installing the PyPI package rather than putting
`.cache/git_src/Qwen3-TTS` on `sys.path` is deliberate: the clone is the disk
guard's to delete, a released wheel is not.

CustomVoice has nine preset timbres and no cloning, so `voice_id` is ignored
and the speaker is chosen from the text digest — deterministic, so a resumed
run re-picks the same voice for the same line, and spread across the speakers
whose native language matches the request, which is where the model sounds
best. Base is the cloning checkpoint and wants the reference clip *and* its
transcript; `axory.refspeakers` writes the transcript to a `.txt` sidecar, so
the sidecar decides between a full clone and `x_vector_only_mode`, which the
upstream docs describe as "quality may be reduced" but which at least works
without a transcript.

The package supports real batching — `generate_custom_voice` takes lists of
text, language and speaker — and the recipe contract does not. That is a real
loss for a 71-hour allocation, but throughput here comes from running several
instances per GPU (`runners.pool`), and widening the contract for one model
would change the signature every other recipe implements.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — the `transformers` pin conflicts with the shared venv.
    SOURCE_CLONES: empty; the package comes from PyPI, not a checkout.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # Brings transformers==4.57.3, accelerate==1.12.0, librosa, einops, and the
    # three unused-on-this-path extras noted in the docstring.
    "qwen-tts==0.1.1",
    "soundfile",
    "numpy",
]

ISOLATED_ENV = True
SOURCE_CLONES: list[str] = []

import hashlib
import os
import threading

# ISO 639-1 -> the language name the checkpoint's `codec_language_id` table is
# keyed by. Matched case-insensitively against the model's own list at load
# time, so a checkpoint that spells one of these differently still resolves.
_LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}

# The nine CustomVoice timbres, grouped by the language the model card calls
# each one's native language. Any speaker can read any language; restricting to
# the native ones where we can is a quality choice, not a constraint, so a
# language with no native speaker falls back to the full roster.
_NATIVE_SPEAKERS = {
    "zh": ("Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"),
    "en": ("Ryan", "Aiden"),
    "ja": ("Ono_Anna",),
    "ko": ("Sohee",),
}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, hf_model_id: str, device: str):
        self.model = model
        self.hf_model_id = hf_model_id
        self.device = device
        self.lock = threading.Lock()
        # `tts_model_type` is "custom_voice" or "base"; the package raises a
        # ValueError naming the type if the wrong `generate_*` is called, so
        # branch on it here instead of discovering it one clip in.
        self.is_base = str(getattr(model.model, "tts_model_type", "")) == "base"
        # Original spelling, keyed by lowercase: the wrapper's public getters
        # lowercase everything, but the validators compare lowercased, so we
        # can hand back whichever case the config actually uses.
        self.languages = {
            str(name).lower(): str(name)
            for name in model.model.get_supported_languages()
        }
        self.speakers = {
            str(name).lower(): str(name)
            for name in model.model.get_supported_speakers()
        }


def _canonical_language(runtime, code: str) -> str:
    name = _LANGUAGE_NAMES.get(code)
    if name is None:
        raise RuntimeError(
            f"Qwen3-TTS has no voice for language {code!r}; it covers "
            + ", ".join(sorted(_LANGUAGE_NAMES))
        )
    canonical = runtime.languages.get(name.lower())
    if canonical is None:
        raise RuntimeError(
            f"{runtime.hf_model_id} does not list {name!r} among its languages "
            f"({', '.join(sorted(runtime.languages.values()))})"
        )
    return canonical


def _pick_speaker(runtime, code: str, digest: int) -> str:
    preferred = [
        runtime.speakers[name.lower()]
        for name in _NATIVE_SPEAKERS.get(code, ())
        if name.lower() in runtime.speakers
    ]
    roster = preferred or sorted(runtime.speakers.values())
    if not roster:
        raise RuntimeError(f"{runtime.hf_model_id} exposes no speakers")
    return roster[digest % len(roster)]


def _reference(voice_id: str):
    """The reference clip and its transcript, or `(None, None)` for no clip."""
    if not voice_id or voice_id in _UNSPECIFIED or not os.path.isfile(voice_id):
        return None, None
    sidecar = os.path.splitext(voice_id)[0] + ".txt"
    transcript = None
    if os.path.isfile(sidecar):
        with open(sidecar, "r", encoding="utf-8") as handle:
            transcript = handle.read().strip() or None
    return voice_id, transcript


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    from qwen_tts import Qwen3TTSModel

    target = str(device) if str(device).startswith("cuda") else "cpu"
    model = Qwen3TTSModel.from_pretrained(
        hf_model_id,
        device_map=target,
        dtype=torch.bfloat16 if target != "cpu" else torch.float32,
        # Not the default: the published configs ask for flash_attention_2 and
        # `from_pretrained` honours that unless overridden. See the docstring.
        attn_implementation="sdpa",
    )
    return _Runtime(model, hf_model_id, target)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    canonical = _canonical_language(runtime, code)

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    torch.manual_seed(digest % (2 ** 31 - 1))

    with runtime.lock:
        if runtime.is_base:
            reference, transcript = _reference(str(voice_id))
            if reference is None:
                raise RuntimeError(
                    f"{runtime.hf_model_id} is the voice-clone checkpoint and "
                    "was given no reference clip"
                )
            wavs, rate = runtime.model.generate_voice_clone(
                text=text,
                language=canonical,
                ref_audio=reference,
                ref_text=transcript,
                # Without the prompt's transcript the package can still clone
                # from the speaker embedding alone, which is worse but is not
                # the truncated output a missing `ref_text` would otherwise give.
                x_vector_only_mode=transcript is None,
            )
        else:
            wavs, rate = runtime.model.generate_custom_voice(
                text=text,
                language=canonical,
                speaker=_pick_speaker(runtime, code, digest),
            )

    if not wavs or wavs[0] is None or len(wavs[0]) == 0:
        raise RuntimeError(f"{runtime.hf_model_id} returned no audio")
    sf.write(out_wav, wavs[0], int(rate))
    return int(rate)
