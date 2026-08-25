"""OmniVoice — hand-written recipe.

`config.json` says `model_type: omnivoice`, which no released `transformers`
knows, so the pipeline and the Auto* classes both stopped at "does not
recognize this architecture" and, with the recipe-writing tier off, nothing
resolved. The architecture ships as its own PyPI package that subclasses
`PreTrainedModel`, so it only needs installing and importing by name — no
checkout, unlike the other two rows in this batch.

ISOLATED ENV, NOT THE SHARED ONE. `omnivoice` requires `transformers>=5.3.0`
and the shared venv is on the release the rest of the catalog needs. It also
hard-depends on `gradio` for its bundled demo, which is another good reason to
keep it off the shared venv.

LICENCE. The code is Apache-2.0 but the *weights* are CC-BY-NC. Everything this
row generates inherits that, the same way Voxtral-TTS and Echo-TTS do.

LANGUAGE. `_resolve_language` logs a warning and silently falls back to
language-agnostic mode for a code it does not know, which for a dataset row
labelled with that language is a quiet quality loss rather than a visible
failure. So the check below is up front and raises. The 646 supported IDs are
mostly ISO 639-3 and the plan's two-letter codes land in them directly; the one
alias is Arabic, which upstream splits into varieties and has no bare `ar`.
"""
PIP_PACKAGES = [
    "omnivoice",
    "soundfile",
]

# See the docstring: the transformers floor is incompatible with the shared venv.
ISOLATED_ENV = True

# `generate` takes lists for text, language, and the per-item clone prompts, and
# splits them internally into a short-clip pass and a chunked long-clip pass.
# Every clip the planner asks for is at most 11 s, so they all take the short
# path and batch cleanly. The decoder is iterative over 32 steps rather than
# autoregressive, and each item carries its reference tokens through the
# context, so this is the ceiling the smoke ladder climbs towards rather than a
# number worth pushing.
MAX_BATCH = 16

import os

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# Codes the plan uses that are not upstream IDs. Arabic is the only one: the map
# carries the varieties (`arq`, `aao`, `arb`, …) and no bare `ar`, and Modern
# Standard is what the corpus is.
_LANGUAGE_ALIASES = {"ar": "arb"}


class _Runtime:
    def __init__(self, model, rate):
        self.model = model
        self.rate = rate
        # Building a clone prompt runs silence removal and an audio-tokenizer
        # encode over the reference. The planner rotates over a handful of clips
        # per language, so the same few paths come back for thousands of clips.
        self._prompts = {}

    def prompt(self, path: str):
        if path not in self._prompts:
            self._prompts[path] = self.model.create_voice_clone_prompt(
                ref_audio=path, ref_text=_reference_text(path),
            )
        return self._prompts[path]


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "OmniVoice is a zero-shot cloner and needs a reference clip; got "
            f"voice_id={voice_id!r}"
        )
    return path


def _reference_text(path: str) -> str:
    """The reference transcript, from the `.txt` sidecar beside the clip.

    Mandatory here even though upstream will accept `ref_text=None`: that path
    loads Whisper large-v3-turbo to transcribe the clip, which is a second
    multi-gigabyte model per worker and an ASR error budget on top of the TTS
    one, for a transcript this pipeline already has on disk.
    """
    sidecar = os.path.splitext(path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"OmniVoice needs the reference transcript and {path} has no .txt "
            "sidecar; without it upstream falls back to loading Whisper per "
            "worker to invent one"
        )
    with open(sidecar, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise RuntimeError(f"the transcript beside {path} is empty")
    return text


def load(hf_model_id: str, device: str):
    import torch
    from omnivoice import OmniVoice

    target = device if str(device).startswith("cuda") else "cpu"
    dtype = torch.float16 if target != "cpu" else torch.float32
    model = OmniVoice.from_pretrained(hf_model_id, device_map=target, dtype=dtype)
    model.eval()
    # Set by `from_pretrained` off the audio tokenizer's feature extractor;
    # 24 kHz for this checkpoint, but read rather than assumed.
    rate = int(model.sampling_rate)
    return _Runtime(model, rate)


def _language(runtime, language: str):
    """An upstream language ID, or None for the deliberate agnostic mode."""
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before the planner has a slice in hand.
        # Answering English keeps the probe on the same path the real work takes.
        return _PROBE_LANGUAGE
    requested = _LANGUAGE_ALIASES.get(requested, requested)
    if requested not in runtime.model.supported_language_ids():
        raise RuntimeError(
            f"OmniVoice does not list {language!r} among its supported "
            "language IDs, and passing it would silently fall back to "
            "language-agnostic synthesis"
        )
    return requested


def _write(runtime, audio, out_wav: str) -> int:
    import numpy as np
    import soundfile as sf

    samples = np.asarray(audio, dtype="float32").squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("OmniVoice produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    references = [_reference_for(voice_id) for voice_id in voice_ids]
    prompts = [runtime.prompt(path) for path in references]
    langs = [_language(runtime, language) for language in languages]

    audios = runtime.model.generate(
        text=list(texts), language=langs, voice_clone_prompt=prompts,
    )

    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            rates.append(_write(runtime, audios[index], out_wav))
        except Exception:
            # One bad clip costs one clip. Raising here would fail the whole
            # call, and since `synthesize` is `_run` with a list of one the
            # single-clip contract is unchanged.
            rates.append(None)
    if not any(rate for rate in rates):
        raise RuntimeError("OmniVoice wrote no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [voice_id], [language])[0]
    if rate is None:
        raise RuntimeError("OmniVoice produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(
        runtime, list(texts), list(out_wavs), list(voice_ids), list(languages),
    )
