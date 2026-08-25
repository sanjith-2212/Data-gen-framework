"""Spark-TTS — hand-written recipe. 42.9 hours in English and Chinese.

The generated recipe for this model is worth reading once, as a warning: it
downloads the checkpoint, loads the tokenizer, and then writes *a 440 Hz sine
wave*, with a comment saying a real implementation would be complex. It loaded
cleanly and failed the probe on both clips, which is the only reason it is not
in the dataset. Nothing about `SparkAudio/Spark-TTS-0.5B` invites a better
guess: the Hub repo is four directories of weights — `LLM/`, `BiCodec/`,
`wav2vec2-large-xlsr-53/` and a `config.yaml` — with no modelling code at all.

The code is on GitHub, so the clone is a hard prerequisite rather than a
fallback. `cli/SparkTTS.py` holds the whole pipeline and it is short: a Qwen2
0.5B emits `<|bicodec_semantic_N|>` tokens, BiCodec turns those plus a global
speaker token sequence back into a 16 kHz waveform, and the speaker tokens come
from running the reference clip through BiCodec's own encoder. That last part is
why this row is `voice=D` and why the recipe requires a reference file.

IT IS LOADED BY PATH, NOT BY NAME. `from cli.SparkTTS import SparkTTS` would
work — `source_clone_dirs()` puts the checkout root on the path — but `cli` is
about the most collidable top-level name a repo could claim, and the worker has
forty other checkouts on that same path. So the file is located from the clone
root and loaded through `importlib`, and only `sparktts` (which is distinctive)
is imported by name.

BF16 FOR THE LANGUAGE MODEL ONLY. `_initialize_inference` calls
`from_pretrained` with no dtype, so the 0.5B autoregressive stage — which is
essentially all of the wall-clock, at up to 3000 sampled tokens per clip — runs
in fp32. Casting it halves that. BiCodec and the Wav2Vec2 feature extractor are
left alone: they are small, they run once per clip, and BiCodec's residual
quantiser is the part of this model most likely to notice reduced precision.

LANGUAGES. Chinese and English, which is the whole of what the 0.5B release was
trained on and exactly what the plan asks of it.

THE REFERENCE TRANSCRIPT HELPS AND IS OPTIONAL. With `prompt_text`, the prompt
carries the reference's *semantic* tokens as well as its global ones and the
model continues a real utterance; without it, only the global speaker tokens are
given. Both are supported paths in `process_prompt`, and the sidecar convention
the framework already uses decides which one this clip gets.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "soundfile",
    "soxr",
    "einops",
    "einx",
    "omegaconf",
    "packaging",
    "safetensors",
    "tqdm",
    "huggingface-hub",
    # The repo pins 4.46.2. Only `AutoTokenizer`, `AutoModelForCausalLM` on a
    # Qwen2 checkpoint and the two `Wav2Vec2` classes are used, all unchanged
    # since; 4.51.3 is the version already proven in the other isolated envs.
    "transformers==4.51.3",
]

ISOLATED_ENV = True

import hashlib
import importlib.util
import os
import sys

_ENTRY = os.path.join("cli", "SparkTTS.py")
_MARKER = os.path.join("sparktts", "models", "audio_tokenizer.py")

# The bilingual pair the 0.5B release was trained on.
_LANGUAGES = {"en", "zh"}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# The card's sampling settings.
_TEMPERATURE = 0.8
_TOP_K = 50
_TOP_P = 0.95


class _Runtime:
    def __init__(self, tts, sample_rate):
        self.tts = tts
        self.sample_rate = sample_rate


def _clone_root() -> str:
    """The Spark-TTS checkout, with its root on `sys.path` for `sparktts`."""
    candidates = list(sys.path)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(os.path.dirname(here), "git_src", "Spark-TTS"))

    for entry in candidates:
        if entry and os.path.isfile(os.path.join(entry, _MARKER)):
            root = os.path.abspath(entry)
            if root not in sys.path:
                sys.path.insert(0, root)
            return root

    raise RuntimeError(
        "no Spark-TTS checkout on sys.path; the Hub repo is weights only and "
        f"the pipeline lives in {_ENTRY} of github.com/SparkAudio/Spark-TTS"
    )


def _spark_class(root: str):
    """`cli/SparkTTS.py`'s `SparkTTS`, loaded by path. See the docstring."""
    path = os.path.join(root, _ENTRY)
    spec = importlib.util.spec_from_file_location("axory_spark_tts_cli", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered before execution so the module is importable by its own name if
    # anything inside it re-imports; `spec.loader.exec_module` does not do this.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.SparkTTS


def _snapshot(hf_model_id: str) -> str:
    if os.path.isdir(hf_model_id):
        return os.path.abspath(hf_model_id)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=hf_model_id,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    root = _clone_root()
    spark_class = _spark_class(root)

    model_dir = _snapshot(hf_model_id)
    for required in ("config.yaml", "LLM", "BiCodec", "wav2vec2-large-xlsr-53"):
        if not os.path.exists(os.path.join(model_dir, required)):
            raise RuntimeError(
                f"{hf_model_id} is missing {required!r}; it is not a Spark-TTS "
                "checkpoint this pipeline can drive"
            )

    target = torch.device(device if str(device).startswith("cuda") else "cpu")
    tts = spark_class(model_dir, device=target)

    # See "BF16 FOR THE LANGUAGE MODEL ONLY".
    if target.type == "cuda" and torch.cuda.is_bf16_supported():
        tts.model = tts.model.to(dtype=torch.bfloat16)

    rate = int(tts.sample_rate)
    return _Runtime(tts, rate)


def _prompt_text(clip_path: str) -> str:
    sidecar = os.path.splitext(clip_path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        return ""
    with open(sidecar, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf
    import torch

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(f"Spark-TTS 0.5B is English and Chinese only, not {code!r}")

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "Spark-TTS clones from a reference clip; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    # `inference` samples, and there is no seed argument. Seeding from the text
    # means a resumed run regenerates the clip it lost identically rather than
    # producing a second, different take of the same sentence.
    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    torch.manual_seed(digest % (2 ** 31 - 1))

    prompt = _prompt_text(candidate)
    wav = runtime.tts.inference(
        text,
        prompt_speech_path=candidate,
        prompt_text=prompt or None,
        temperature=_TEMPERATURE,
        top_k=_TOP_K,
        top_p=_TOP_P,
    )

    samples = np.asarray(wav, dtype="float32").reshape(-1)
    if samples.size == 0:
        raise RuntimeError("Spark-TTS produced an empty waveform")

    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
