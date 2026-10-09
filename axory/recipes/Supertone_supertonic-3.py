"""Supertonic — the PyPI package, not the checkout, and not `transformers`.

74.9 hours on this row and every automated tier lost it for the same reason:
`Supertone/supertonic-3` is four bare `.onnx` files plus two JSON tables. There
is no `config.json`, no `model_type`, no `auto_map` — nothing for `Auto*` to
dispatch on and nothing for `pipeline()` to build. The reader is the project's
own `supertonic` package, which knows the file names, the tokeniser table and
the four-stage call order.

THE ROW WAS POINTING AT THE WRONG RELEASE. `Supertone/supertonic` is v1:
English-only, and that is where the catalog's `("en", "ko")` came from. The
workbook asks for 31 languages, which is exactly `supertonic-3`'s documented
set, so this was an under-reach and not a workbook error. The catalog now
prefers `-3` and lists the 24 of those 31 the corpus covers. `load()` still
reads whichever repo it was handed and sets `is_multilingual` from the package's
own table, so if `-3` ever disappears and the row resolves to v2 or v1 the
language handling degrades correctly instead of lying.

CPU, ON PURPOSE. `DEFAULT_ONNX_PROVIDERS` upstream is `["CPUExecutionProvider"]`
and this recipe does not extend it. The model is 66M parameters and runs at
several hundred times realtime on a core or two; the row's whole 74.9 hours is
well under an hour of wall clock. Putting it on a GPU would win nothing
measurable and would take a slot away from the models that are actually
GPU-bound. `device` is therefore accepted and ignored — deliberately, so read
the throughput numbers for this row as CPU numbers.

That also makes this the one row that wants *many* instances: sessions are
independent, there is no shared CUDA context, and the ceiling is cores rather
than VRAM. `intra_op_num_threads` is pinned low for exactly that reason — see
`_thread_count`.

VOICES COME FROM THE TEXT. The release ships ten fixed styles (`F1..F5`,
`M1..M5`; the workbook says twelve, which counts the hosted API's set). The
generation planner only sources reference clips for `voice="clone"` rows, so a
preset row is handed the literal string `"default"` on every single request —
follow that literally and all 74.9 hours come out in one voice. The style is
picked from a hash of the text instead: stable across a resume, stable across
processes (`hashlib`, not `hash()`, which is salted per interpreter), and even
across the ten. An explicit style name is still honoured, which is what makes
`tools/try_recipe.py --ref M3` work.

TEXT IS VALIDATED, NOT REPAIRED. `validate_text` raises on any character
outside the unicode indexer, and this recipe lets it: a rejected clip lands in
`_rejected/` with the reason attached, which is the honest outcome. The one
exception is NFKC plus the typographic punctuation fold in `_normalise` —
a curly apostrophe and a straight one are the same spoken word, so mapping them
changes nothing about what is said. Deleting an unsupported character *would*
change it, while the metadata went on claiming the original text, so that is
not done.

Output is 44.1 kHz and read off the loaded model rather than written down here,
since the three releases need not agree.
"""
# `supertonic` pins `onnxruntime==1.23.1` and wants numpy>=1.26; the shared venv
# is a torch/transformers environment that has no business acquiring an ONNX
# Runtime pin, and nothing here imports torch at all. Cheap env, ~200 MB.
PIP_PACKAGES = ["supertonic", "soundfile", "numpy"]

ISOLATED_ENV = True

# `requires-python = ">=3.10"`. Written down so a future 3.13 default fails here
# rather than inside `pip install onnxruntime==1.23.1`, which has no 3.13 wheel.
PYTHON_VERSION = "3.12"

# `.cache/git_src/supertonic` exists and its `py/` directory owns a top-level
# module called `helper` — about as collidable a name as there is. Nothing is
# imported from any checkout; the package comes from PyPI.
SOURCE_CLONES = []


import hashlib
import os
import unicodedata

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# The ten released styles. Language-independent, so all of them speak Hindi;
# the pipeline rotates `voice_id` through this list.
HINDI_VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]

# Hub id -> the package's own model name. `TTS(model=...)` takes the latter and
# resolves the repo and its pinned revision itself.
_MODEL_FOR_REPO = {
    "supertone/supertonic-3": "supertonic-3",
    "supertone/supertonic-2": "supertonic-2",
    "supertone/supertonic": "supertonic",
}

# Upstream defaults, restated because they are quality knobs rather than
# incidental: 8 denoising steps is the released recommendation, and 1.05 is the
# speed the voice styles were tuned at.
_TOTAL_STEPS = 8
_SPEED = 1.05

# Typographic characters the unicode indexer does not carry, mapped to the ASCII
# they are typographic variants *of*. Every pair here is the same spoken word.
_PUNCTUATION = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "―": "-", "−": "-",
    "…": "...", " ": " ", " ": " ", " ": " ",
    "​": "", "﻿": "",
}


class _Runtime:
    def __init__(self, tts, sample_rate, voices, multilingual, languages):
        self.tts = tts
        self.sample_rate = sample_rate
        self.voices = voices
        self.multilingual = multilingual
        self.languages = languages
        # `get_voice_style` re-reads and re-parses a JSON file of style vectors
        # on every call; there are ten of them and a worker will ask for the
        # same ones tens of thousands of times.
        self.styles: dict = {}


def _model_name(hf_model_id: str) -> str:
    key = str(hf_model_id or "").strip().lower()
    if key in _MODEL_FOR_REPO:
        return _MODEL_FOR_REPO[key]
    raise RuntimeError(
        f"{hf_model_id!r} is not one of the three Supertonic releases the "
        f"package knows how to load ({', '.join(sorted(_MODEL_FOR_REPO))})"
    )


def _cache_dir(model_name: str) -> str:
    """Where the ONNX files land.

    The package's default is `~/.cache/supertonic3`, outside every directory
    this project's disk-eviction pass knows to look — and disk is the binding
    constraint on this host. Anchored under `HF_HOME` instead, in a per-model
    subdirectory because `SUPERTONIC_CACHE_DIR` overrides the location for
    *all* models and two of them would otherwise overwrite each other's files.
    """
    root = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(root, "supertonic", model_name)


def _thread_count() -> int:
    """Intra-op threads per session.

    ONNX Runtime's default is one thread per core, which is right for one
    session on an idle box and catastrophic for the twenty-odd concurrent
    instances this row is meant to run: 20 x 56 threads on 56 cores spends more
    time in the scheduler than in the model. Two is enough to keep a 66M-param
    graph busy. `SUPERTONIC_INTRA_OP_THREADS` still wins if the smoke run's
    parallelism ladder finds a better number.
    """
    override = os.environ.get("SUPERTONIC_INTRA_OP_THREADS")
    if override and override.strip().isdigit():
        return max(1, int(override.strip()))
    return 2


def load(hf_model_id: str, device: str):
    # See the docstring: this row is CPU-only and that is the intended
    # configuration, not a fallback.
    del device

    from supertonic import TTS
    from supertonic.config import AVAILABLE_LANGUAGES

    model_name = _model_name(hf_model_id)
    tts = TTS(
        model=model_name,
        model_dir=_cache_dir(model_name),
        auto_download=True,
        intra_op_num_threads=_thread_count(),
        # Four sequential ONNX graphs with no branch between them; there is
        # nothing for inter-op parallelism to overlap.
        inter_op_num_threads=1,
    )

    voices = sorted(tts.voice_style_names)
    if not voices:
        raise RuntimeError(
            f"{hf_model_id} downloaded but shipped no voice styles; without one "
            "there is nothing to condition the vector estimator on"
        )
    return _Runtime(
        tts=tts,
        sample_rate=int(tts.sample_rate),
        voices=voices,
        multilingual=bool(tts.is_multilingual),
        languages=set(AVAILABLE_LANGUAGES),
    )


def _normalise(text: str) -> str:
    """NFKC plus the typographic punctuation fold. Nothing is dropped.

    See the docstring for where the line is: this maps characters onto the
    ASCII they are variants of, and stops there.
    """
    folded = unicodedata.normalize("NFKC", text)
    return "".join(_PUNCTUATION.get(char, char) for char in folded)


def _style(runtime, voice_id: str, text: str):
    """The voice style for this request, cached.

    A recognised style name wins. Otherwise — which is every request the
    generation planner makes, since it sends `"default"` for preset rows — the
    style is chosen by a stable digest of the text, so the ten voices are spread
    evenly over the row and a resume reproduces the same assignment.
    """
    candidate = (voice_id or "").strip()
    if candidate and candidate.lower() not in _UNSPECIFIED:
        match = next((v for v in runtime.voices if v.lower() == candidate.lower()), None)
        if match is None:
            raise RuntimeError(
                f"voice_id {voice_id!r} is not one of this release's styles "
                f"({', '.join(runtime.voices)})"
            )
        name = match
    else:
        digest = hashlib.sha1(text.encode("utf-8")).digest()
        name = runtime.voices[digest[0] % len(runtime.voices)]

    if name not in runtime.styles:
        runtime.styles[name] = runtime.tts.get_voice_style(name)
    return name, runtime.styles[name]


def _language(runtime, language: str):
    """A code the loaded release accepts, or None to let it choose.

    `synthesize` *raises* on a code outside `AVAILABLE_LANGUAGES`, and the
    protocol's placeholder — the literal `"Auto"` — is one of those. Mapping the
    placeholders to `None` gets the package's own default: `"na"` on the
    multilingual releases, which is its documented "unknown language" path, and
    ignored entirely on v1. An unknown *real* code falls through to `None` too
    rather than raising, because the catalog restricts this row to codes the
    release documents and a mismatch there means the row resolved to a smaller
    release than expected — degrading to `"na"` is better than losing the clip.
    """
    candidate = (language or "").strip().lower()
    if not candidate or candidate in _UNSPECIFIED:
        return None
    if not runtime.multilingual:
        return None
    if candidate not in runtime.languages:
        return None
    return candidate


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf

    prepared = _normalise(text).strip()
    if not prepared:
        raise RuntimeError("nothing left to speak after normalisation")

    _, style = _style(runtime, voice_id, prepared)

    wav, duration = runtime.tts.synthesize(
        prepared,
        voice_style=style,
        total_steps=_TOTAL_STEPS,
        speed=_SPEED,
        # Default is 300 characters (120 for Korean) and a clip here is under a
        # hundred, so this never chunks and no inter-chunk silence is inserted.
        max_chunk_length=None,
        lang=_language(runtime, language),
        verbose=False,
    )

    # The latent is allocated in whole chunks, so the waveform is padded past
    # the predicted duration; upstream's own example trims by exactly this.
    # Without it every clip carries up to a chunk of trailing silence, which the
    # duration column would then be wrong about.
    keep = int(float(duration[0]) * runtime.sample_rate)
    samples = wav[0][:keep] if 0 < keep <= wav.shape[1] else wav[0]
    if samples.size == 0:
        raise RuntimeError("Supertonic produced an empty waveform")

    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
