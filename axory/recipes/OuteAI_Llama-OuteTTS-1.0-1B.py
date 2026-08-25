"""OuteTTS — hand-written recipe. 47.8 hours in English, Chinese, Spanish and Arabic.

The automated attempts died at `NameError: name 'outetts' is not defined` — the
LLM copied the README's snippet, which calls `outetts.Interface(...)` after an
`import outetts` the generated recipe dropped. Fixing the import alone would not
have helped: the README's snippet asks for the llama.cpp backend, which means
compiling `llama-cpp-python` with CUDA in every worker env, and the speaker it
loads is the one default English voice — the wrong thing entirely for a row the
plan marks `voice=D`, cloning, in four languages.

WHAT THIS MODEL ACTUALLY IS. A 1B Llama that emits interleaved DAC codec tokens,
decoded by a Descript audio codec at 24 kHz. Everything specific to it lives in
the `outetts` package: a windowed repetition penalty, the codec, the speaker
serialisation. Version 0.4.4 of that package is what the source clone holds, and
`PIP_PACKAGES` is what it imports — with `dac`, `whisper` and `wav_tokenizer`
excluded, because the clone vendors those three itself.

THE `transformers` PIN IS NOT COSMETIC. `models/hf_model.py` reaches into
`transformers.generation.utils` and rebinds `RepetitionPenaltyLogitsProcessor`
to its own windowed version. The model's own card is emphatic that penalising
the whole context — what the stock processor does — produces broken audio, and
that rebinding only takes effect while `_get_logits_processor` still resolves
the name in that module, which is true in 4.52 and not in 5.x. So the repo's
`transformers==4.52.3` is honoured exactly, and this recipe is isolated.

SPEAKERS COST A WHISPER PASS, ONCE. The v3 speaker format is not an embedding;
it is a per-word structure pairing each word with its codec frames, so building
one needs word-level timings, and `create_speaker` gets them by running Whisper
turbo over the clip. Our sidecar transcripts cannot substitute — `create_speaker`
says so and ignores a transcript that is passed. That is fine as long as it
happens once per reference rather than once per clip, so the built speaker is
cached to disk under `~/.cache/axory/outetts_speakers`, keyed by the clip's
content. The cache is deliberately outside the run directory: it survives the
disk guard, and a resumed run reuses it instead of re-transcribing.

`whisper.load_model` is also memoised, because `transcribe_once_word_level`
reloads the 1.5 GB model on every call and a worker meeting eight new references
in a row would otherwise load it eight times.

WRITING AUDIO. `interface.generate()` returns a `ModelOutput` that has already
resampled the codec's 24 kHz to 44.1 kHz, and `save()` writes that. We want the
native rate — the dataset is FLAC at whatever the model produces — so the two
calls `generate` makes are made here instead, and the decoded tensor is written
at `audio_codec.sr`. Nothing is skipped: `chunk_generation` is the same default
path, chunking included.

LOGGING. `outetts` logs through `loguru` at INFO and narrates every chunk, every
speaker load and every Whisper call to stderr. At several clips a second that
buries the worker's own log, so the recipe raises loguru's floor to WARNING —
which still surfaces the "no audio tokens found" case, and that one is re-raised
here anyway.

THE llama.cpp IMPORT IS NOT OPTIONAL, EVEN UNUSED. `outetts/__init__.py` imports
`Interface`, which imports `version/interface.py`, which imports
`models/gguf_model.py` at module scope — and that module *re-raises* when
`llama_cpp` is missing rather than degrading to "GGUF unavailable". So choosing
`Backend.HF` does not spare us the dependency: `import outetts` itself fails with
`ImportError: llama.cpp Python bindings not found`, which is how resolve pass 3
lost this row. Building `llama-cpp-python` against CUDA in a venv this recipe
never asks to use costs several minutes of compilation per rebuild and buys
nothing, so `_stub_llama_cpp` puts a placeholder module in `sys.modules` first.
The placeholder exists to be imported and not called: `GGUFModel.__init__` would
touch `Llama`, and its only caller is the backend we do not select.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "einops",
    "pyyaml",
    "soundfile",
    "tqdm",
    "requests",
    "aiohttp",
    "huggingface_hub",
    "loguru",
    "natsort",
    "polars",
    "inflect",
    "ftfy",
    # The codec: `outetts/dac/interface.py` is a thin wrapper over the real
    # `dac` package, and it loudness-normalises with `pyloudnorm`, which is not
    # in the repo's requirements but is imported at module scope.
    "descript-audio-codec",
    "pyloudnorm",
    "encodec",
    # Word-level timings for speaker creation. `openai-whisper`, not
    # `faster-whisper`: the vendored `outetts/whisper/transcribe.py` calls
    # `whisper.load_model`.
    "openai-whisper>=20240930",
    # Text normalisation. `utils/preprocessing.py` imports both at module scope,
    # so Japanese tokenisation is a hard dependency even for an English clip.
    "uroman",
    "mecab-python3",
    "unidic-lite",
    # See "THE `transformers` PIN IS NOT COSMETIC".
    "transformers==4.52.3",
]

# `torchvision` is in the repo's requirements and nothing imports it; left out
# because pinning it alongside an unpinned torch is how `repair_torch_for_host`
# ends up unable to swap in the sm_120 build. `llama-cpp-python`, `sounddevice`,
# `pygame` and `matplotlib` are the llama.cpp backend and the playback helpers.
ISOLATED_ENV = True

import hashlib
import os
import threading

# Hub id tail -> (`Models` enum name, `InterfaceVersion` enum name). Written out
# rather than derived, because the mapping is not a pattern: 1.0 is V3 and every
# 0.x release is V1 or V2, with a different codec behind each.
_VERSIONS = {
    "Llama-OuteTTS-1.0-1B": ("VERSION_1_0_SIZE_1B", "V3"),
    "OuteTTS-1.0-0.6B": ("VERSION_1_0_SIZE_0_6B", "V3"),
    "OuteTTS-0.3-1B": ("VERSION_0_3_SIZE_1B", "V2"),
    "OuteTTS-0.3-500M": ("VERSION_0_3_SIZE_500M", "V2"),
    "OuteTTS-0.2-500M": ("VERSION_0_2_SIZE_500M", "V2"),
    "OuteTTS-0.1-350M": ("VERSION_0_1_SIZE_350M", "V1"),
}

# The languages the 1.0 card documents. `language` never reaches the model — it
# reads the script off the text — so this is a gate, not a parameter, and it is
# here so an unsupported language is a named skip rather than silent gibberish.
_LANGUAGES = {
    "en", "ar", "zh", "nl", "fr", "de", "it", "ja", "ko", "lt", "pl", "pt",
    "ru", "es", "hu",
}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Speaker structures, keyed by reference-clip content. Outside the run directory
# on purpose; see the docstring.
_SPEAKER_CACHE = os.path.join(
    os.path.expanduser("~"), ".cache", "axory", "outetts_speakers"
)


class _Runtime:
    def __init__(self, interface, sample_rate):
        self.interface = interface
        self.sample_rate = sample_rate
        self.speakers: dict = {}
        self.lock = threading.Lock()


def _quiet_loguru() -> None:
    import sys

    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")


def _stub_llama_cpp() -> None:
    """Satisfy `gguf_model.py`'s module-scope import without llama.cpp.

    See "THE llama.cpp IMPORT IS NOT OPTIONAL, EVEN UNUSED". Only three names
    are read at import time — `Llama`, `llama_token_is_eog` and `__version__`,
    the last of which goes straight into `packaging.version.parse`, so it has to
    be a parseable string. A real install would win: the stub is only inserted
    when the import genuinely fails.
    """
    import sys

    if "llama_cpp" in sys.modules:
        return
    try:
        import llama_cpp  # noqa: F401  (present in some environments)
    except Exception:
        pass
    else:
        return

    import types

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError(
            "this recipe runs OuteTTS on the transformers backend; the GGUF "
            "path needs a real llama-cpp-python build, which is deliberately "
            "not installed"
        )

    module = types.ModuleType("llama_cpp")
    module.__version__ = "0.0.0"
    module.Llama = _unavailable
    module.llama_token_is_eog = _unavailable
    sys.modules["llama_cpp"] = module


def _memoise_whisper() -> None:
    """Load each Whisper checkpoint once per process, not once per reference."""
    import functools

    import whisper

    if getattr(whisper.load_model, "__wrapped__", None) is not None:
        return
    whisper.load_model = functools.lru_cache(maxsize=2)(whisper.load_model)


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    _quiet_loguru()
    _stub_llama_cpp()

    import outetts

    tail = hf_model_id.rsplit("/", 1)[-1]
    known = _VERSIONS.get(tail)
    if known is None:
        raise RuntimeError(
            f"{hf_model_id} is not an OuteTTS release this recipe knows; the "
            f"interface version decides the codec and cannot be guessed "
            f"(known: {', '.join(sorted(_VERSIONS))})"
        )
    model_name, interface_version = known

    use_cuda = str(device).startswith("cuda")
    # `ModelConfig` leaves `dtype` at None, which `from_pretrained` reads as
    # fp32 — 4 GB and roughly half the throughput for a model released in bf16.
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
        torch.float16 if use_cuda else torch.float32
    )

    config = outetts.ModelConfig(
        model_path=hf_model_id,
        tokenizer_path=hf_model_id,
        interface_version=getattr(outetts.InterfaceVersion, interface_version),
        backend=outetts.Backend.HF,
        device=str(device) if use_cuda else "cpu",
        dtype=dtype,
        max_seq_length=outetts.models.info.MODEL_INFO[
            getattr(outetts.Models, model_name)
        ]["max_seq_length"],
        verbose=False,
    )

    interface = outetts.Interface(config=config)
    rate = int(interface.audio_codec.sr)

    os.makedirs(_SPEAKER_CACHE, exist_ok=True)
    return _Runtime(interface, rate)


def _clip_key(clip_path: str) -> str:
    """A cache key for a reference clip: its bytes, not its path.

    The framework picks references out of a working directory that is emptied
    and refilled, so the same clip can arrive under a different name — and two
    different clips can arrive under the same one.
    """
    digest = hashlib.sha256()
    with open(clip_path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:32]


def _speaker(runtime, clip_path: str) -> dict:
    key = _clip_key(clip_path)

    with runtime.lock:
        cached = runtime.speakers.get(key)
    if cached is not None:
        return cached

    path = os.path.join(_SPEAKER_CACHE, f"{key}.json")
    if os.path.isfile(path):
        try:
            speaker = runtime.interface.load_speaker(path)
        except Exception:
            # A truncated write from a killed worker, or a speaker built by a
            # different interface version. Rebuilding is cheap next to being
            # stuck, and `save_speaker` below overwrites it.
            speaker = None
        if speaker:
            with runtime.lock:
                runtime.speakers[key] = speaker
            return speaker

    _memoise_whisper()
    speaker = runtime.interface.create_speaker(clip_path)
    # Written aside and renamed: `save_speaker` is a plain `json.dump`, and a
    # worker killed part-way through one would otherwise leave a truncated file
    # that every later run has to fail on before rebuilding.
    # The `.json` tail is required: `save_speaker` appends one to any path
    # without it, and would then rename a file that does not exist.
    staging = f"{path}.{os.getpid()}.tmp.json"
    runtime.interface.save_speaker(speaker, staging)
    os.replace(staging, path)

    with runtime.lock:
        runtime.speakers[key] = speaker
    return speaker


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    import outetts

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(f"OuteTTS does not document support for {code!r}")

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "OuteTTS clones from a reference clip; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    config = outetts.GenerationConfig(
        text=text,
        speaker=_speaker(runtime, candidate),
        generation_type=outetts.GenerationType.CHUNKED,
        # The card's numbers, which the card is unusually insistent about.
        sampler_config=outetts.SamplerConfig(
            temperature=0.4, repetition_penalty=1.1, repetition_range=64,
            top_k=40, top_p=0.9, min_p=0.05,
        ),
    )

    # `interface.generate()` would wrap this in a `ModelOutput` and resample
    # 24 kHz to 44.1 kHz on the way; these are the two calls it makes.
    tokens = runtime.interface.chunk_generation(config)
    audio = runtime.interface.get_audio(tokens)
    if audio is None:
        raise RuntimeError("OuteTTS emitted no audio tokens")

    samples = audio.detach().to("cpu", dtype=torch.float32).reshape(-1)
    if samples.numel() == 0:
        raise RuntimeError("OuteTTS decoded an empty waveform")

    sf.write(out_wav, samples.numpy(), runtime.sample_rate)
    return runtime.sample_rate
