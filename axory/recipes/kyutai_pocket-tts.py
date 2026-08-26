"""Pocket-TTS — hand-written recipe.

The Hub repo has no `config.json` at all: `library_name: pocket-tts` and a tree
of `embeddings*/`, `embeddings_v2/`, `embeddings_v3/` safetensors. There is
nothing for the pipeline or the Auto* classes to introspect, so the solver never
got as far as an architecture name. The weights are fetched by the package from
a YAML config it resolves itself, which is why `load()` below ignores
`hf_model_id` for everything except the identity check.

CPU MODEL, RUN ON THE GPU ANYWAY. Upstream's pitch is "does not require the gpu
version of PyTorch" and `load_model` has no device argument — it builds Mimi
explicitly on CPU. But nothing pins it there: `.to("cuda")` moves the flow LM
and the codec together and generation is ~6.6x real time per instance instead of
the advertised ~6x on a laptop CPU. At 100M parameters a dozen instances fit on
one card with room to spare, so this row's throughput comes from the instance
ladder, not from the device.

NO BATCH API. `generate_audio` takes one `model_state` and one string, and the
docstring says outright that it is not thread-safe and that concurrent work
wants separate instances. That is exactly what the pool gives it, so there is no
`synthesize_batch` here and the ladder is left to find the instance count.

SIX LANGUAGES, ONE CHECKPOINT EACH. The model card says "English only at the
moment", but package 3.0.2's `load_model` accepts `english`, `french_24l`,
`german_24l`, `spanish_24l`, `italian` and `portuguese`, each a separate config
and separate weights. `load()` takes no language, so the runtime holds a lazy
`{language: model}` map and builds a checkpoint the first time a slice asks for
it. Six 100M models is well under a gigabyte, and a worker only ever pays for
the languages its own slices use. An undocumented language raises rather than
falling through to English, which would put English phonemes under another
label.

VOICE STATES ARE CACHED. `get_state_for_audio_prompt` runs a Mimi encode over
the reference and is the expensive half of a short clip (0.3 s against 0.4 s of
generation). The planner rotates over a handful of references per language, so
the same few paths return thousands of times; keyed by (language, path) because
each language's model produces its own state.

`copy_state=True` IS LOAD-BEARING. `generate_audio` mutates the state it is
given unless told to copy it. The cache hands out the same object for every clip
of a voice, so without the copy the second clip would continue from the end of
the first.
"""
# `pocket-tts` adds only itself and `beartype` to the shared venv — its floors
# (`torch>=2.5`, `numpy>=2`) are already met — so this recipe stays out of an
# isolated environment and off the 68 GB those cost.
PIP_PACKAGES = [
    "pocket-tts",
    "soundfile",
    "torch",
]

import os

# Plan code -> the `language=` config name `TTSModel.load_model` accepts. The
# `_24l` suffix is upstream's 24-layer variant and is simply what those three
# are called; there is no un-suffixed alternative.
_CONFIGS = {
    "en": "english",
    "fr": "french_24l",
    "de": "german_24l",
    "es": "spanish_24l",
    "it": "italian",
    "pt": "portuguese",
}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, device):
        self.device = device
        self.rate = 0
        self._models = {}
        self._states = {}

    def model(self, config: str):
        """The checkpoint for one language, built on first use."""
        if config not in self._models:
            from pocket_tts import TTSModel

            model = TTSModel.load_model(language=config)
            if self.device != "cpu":
                model = model.to(self.device)
            self._models[config] = model
            # Every config in this family is 24 kHz, but it is read off the
            # first one loaded rather than assumed, and cross-checked after.
            rate = int(model.sample_rate)
            if self.rate and rate != self.rate:
                raise RuntimeError(
                    f"pocket-tts config {config!r} is {rate} Hz but this worker "
                    f"is already writing {self.rate} Hz"
                )
            self.rate = rate
        return self._models[config]

    def state(self, config: str, path: str):
        key = (config, path)
        if key not in self._states:
            self._states[key] = self.model(config).get_state_for_audio_prompt(path)
        return self._states[key]


def _config(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists.
        return _CONFIGS["en"]
    code = requested.split("-")[0]
    if code not in _CONFIGS:
        raise RuntimeError(
            f"pocket-tts has no checkpoint for {language!r}; it ships "
            f"{', '.join(sorted(_CONFIGS))} and falling back to English would "
            "mislabel the output"
        )
    return _CONFIGS[code]


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "pocket-tts is a zero-shot cloner and needs a reference clip; got "
            f"voice_id={voice_id!r}"
        )
    return path


def load(hf_model_id: str, device: str):
    # The package resolves its own weights from a config name, so the Hub id is
    # only ever a label here. Guarding it stops this recipe from silently
    # standing in for `kyutai/pocket-tts-without-voice-cloning`, the sibling
    # candidate, whose whole point is that the cloning path is absent.
    if "pocket-tts" not in str(hf_model_id):
        raise RuntimeError(f"this recipe is for kyutai/pocket-tts, not {hf_model_id!r}")
    if "without-voice-cloning" in str(hf_model_id):
        raise RuntimeError(
            "kyutai/pocket-tts-without-voice-cloning has no reference-audio "
            "path; this recipe clones and would have nothing to condition on"
        )

    target = device if str(device).startswith("cuda") else "cpu"
    runtime = _Runtime(target)
    # Build English up front so a load failure surfaces at load time rather than
    # on the first clip, and so `rate` is populated for the caller.
    runtime.model(_CONFIGS["en"])
    return runtime


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf

    config = _config(language)
    state = runtime.state(config, _reference_for(voice_id))
    audio = runtime.model(config).generate_audio(state, text, copy_state=True)

    samples = audio.squeeze().detach().float().cpu().numpy()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("pocket-tts produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate
