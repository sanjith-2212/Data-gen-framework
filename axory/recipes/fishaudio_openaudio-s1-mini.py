"""OpenAudio S1-mini — hand-written recipe.

`config.json` says `model_type: dual_ar`, which is not a Transformers
architecture and never will be: the checkpoint is a `model.pth` of raw tensors
plus a `tokenizer.tiktoken`, read by fish-speech's own `DualARTransformer`. The
Auto* classes cannot even parse the config, so nothing auto-wired — the failure
was `could not resolve a backend`, not a wrong answer.

TWO FISH ROWS, TWO CHECKOUTS. The sheet has both this model and S2-Pro, and
until this recipe existed both resolved onto `openaudio-s1-mini`, which would
have spent 144.9 hours on one model wearing two names. They are genuinely
different checkpoints — 28 layers at dim 1024 here against 36 at dim 2560 there
— and, more awkwardly, they need *different revisions of the same repository*.
`fish_speech.tokenizer.FishTokenizer` was rewritten for S2: on `main` it is
`AutoTokenizer.from_pretrained(path)`, which on this repo hits `model_type:
dual_ar` and raises, and the caller catches that and carries on with
`semantic_begin_id = semantic_end_id = 0` — a warning, not an error, and then
silence where the audio should be. The S1-era tokenizer reads
`tokenizer.tiktoken` directly. So this recipe pins the checkout to the last
commit before the S2 rewrite and keeps it in its own directory; see `_COMMIT`.

PINNED, NOT JUST CLONED. `SOURCE_CLONES` restricts which checkouts reach the
worker's path, but it says nothing about what revision they are at, and both
Fish recipes want `fish_speech` from the same URL. Hence a separate clone
directory per row and an explicit `git checkout` of the recorded commit on every
load: cheap when it is already there, and the only thing standing between this
row and a silently retokenised model.

REFERENCE TRANSCRIPT REQUIRED. `ServeReferenceAudio` carries `audio` and `text`
together, and `generate_long` splices the prompt text and the target text into
one conversation turn. An empty `text` tells the model the reference audio says
nothing, so this row is `needs_ref_text=True` and the generator narrows it to
languages where a transcribed reference exists. All thirteen of this model's
languages have one.

NO TORCHCODEC, AND NO `torchaudio.functional.resample` EITHER.
`ReferenceLoader.load_audio` is `torchaudio.load(...)`, which since torchaudio
2.9 is a wrapper that raises `ImportError: TorchCodec is required`; installing
torchcodec means pinning a matched FFmpeg into the venv to read a WAV that
soundfile already reads. The obvious replacement resamples with
`torchaudio.functional.resample`, and that is worth avoiding too — it is a
compiled kernel whose ABI has to match the torch it was built against, and this
host's envs deliberately swap torch for an sm_120 build after install. `soxr` is
what librosa resamples with, is already in this env behind
`descript-audiotools`, and is pure of any of that.

NO BATCH API. `launch_thread_safe_queue` sets `max_batch_size=1` on the KV cache
and serves one `GenerateRequest` at a time from a single worker thread, so there
is no batch axis to use. Throughput on this row comes from the instance ladder.

NON-COMMERCIAL. The weights are CC-BY-NC-SA-4.0 and the gate asks you to tick
"I agree to use this model for non-commercial use ONLY". Recorded here so the
licence travels with the data rather than living in a spreadsheet.
"""
# Fish's `pyproject.toml` asks for `torch==2.8.0`, `transformers<=4.57.3` and
# `datasets==2.18.0`, plus gradio, wandb, pyaudio and modelscope — a server's
# dependency list, not an inference one. This is the import closure actually
# reached by `load()` and `synthesize()`, verified by walking `sys.modules`
# after a successful synthesis. `transformers` is only here because
# `fish_speech.tokenizer` imports `AutoTokenizer` at module scope; the S1
# tokenizer never calls it. `soxr` and `soundfile` replace the torchaudio file
# I/O described in the docstring.
#
# `protobuf` carries `--no-deps` so it is installed last and on its own:
# `descript-audiotools` pins `protobuf<3.20` while fish's own generated proto
# code wants `>=3.20`, and resolving both in one batch simply fails. Upstream
# solves this with a uv `override-dependencies` entry; this is the same
# override spelled in the vocabulary the installer understands.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "transformers<=4.57.3",
    "tiktoken",
    "lightning",
    "hydra-core",
    "loguru",
    "loralib",
    "pyrootutils",
    "natsort",
    "einops",
    "pydantic",
    "safetensors",
    "huggingface_hub",
    "librosa",
    "soundfile",
    "soxr",
    "descript-audio-codec",
    "protobuf>=3.20,<6 --no-deps",
]

# `transformers` is a protected package and this row needs it held below 5.x.
ISOLATED_ENV = True

# Its own directory, because the S2-Pro row wants `fish-speech` at `main`.
SOURCE_CLONES = ["fish-speech-s1"]


import os
import sys

_WEIGHTS_REPO = "fishaudio/openaudio-s1-mini"

_REPO_URL = "https://github.com/fishaudio/fish-speech.git"
_CLONE_NAME = "fish-speech-s1"
_CLONE_PROBE = os.path.join("fish_speech", "inference_engine", "__init__.py")

# "Finetune support of OpenAudio-S1" (#1115), 2025-10-20 — the last commit
# before the S2 beta replaced the tiktoken tokenizer. See the docstring.
_COMMIT = "781bf1cd7afef831fc58928a6444a2161449dae5"

# The model card's list, which is also exactly what the frozen plan asks of this
# row. S2-Pro's is far longer; this checkpoint is the smaller, older one.
_SUPPORTED = {
    "zh", "en", "de", "ja", "fr", "es", "ko",
    "ar", "nl", "ru", "it", "pl", "pt",
}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# `ServeTTSRequest`'s own defaults, restated so a change upstream cannot quietly
# move this dataset. `chunk_length` is the character width at which
# `generate_long` splits and re-joins; every clip here is one short sentence, so
# it never fires, but a zero would disable iterative prompting entirely.
_MAX_NEW_TOKENS = 1024
_TOP_P = 0.8
_REPETITION_PENALTY = 1.1
_TEMPERATURE = 0.8
_CHUNK_LENGTH = 200

_patched = False


class _Runtime:
    def __init__(self, engine, rate):
        self.engine = engine
        self.rate = int(rate)
        # `use_memory_cache="on"` already caches the VQ encode by audio hash
        # inside the engine; this only saves re-reading the file and its
        # sidecar, which the planner asks for thousands of times per language.
        self._refs = {}

    def reference(self, path: str):
        if path not in self._refs:
            with open(path, "rb") as handle:
                audio = handle.read()
            self._refs[path] = (audio, _reference_text(path))
        return self._refs[path]


def _language(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists.
        return "en"
    code = requested.split("-")[0]
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"{_WEIGHTS_REPO} does not list {language!r}; it speaks "
            f"{', '.join(sorted(_SUPPORTED))} and synthesising anything else "
            "would file foreign phonemes under a language it was never trained on"
        )
    return code


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "Fish Audio is a zero-shot cloner and needs a reference clip; got "
            f"voice_id={voice_id!r}"
        )
    return path


def _reference_text(path: str) -> str:
    """The reference transcript, from the `.txt` sidecar beside the clip."""
    sidecar = os.path.splitext(path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"{_WEIGHTS_REPO} needs the reference transcript and {path} has no "
            ".txt sidecar"
        )
    with open(sidecar, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise RuntimeError(f"the transcript beside {path} is empty")
    return text


def _git_src() -> str:
    """The directory the framework keeps its source checkouts in."""
    marker = "/git_src/"
    for entry in sys.path:
        if entry and marker in entry:
            return entry[: entry.index(marker) + len(marker) - 1]
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "axory_src")


def _ensure_clone() -> str:
    """Check out `fish_speech` at `_COMMIT`, and make it importable.

    Unlike the usual `SOURCE_CLONES` cold-start guard this also *verifies the
    revision*, because the two Fish rows share a URL and disagree about which
    commit they want. A checkout sitting at the wrong one imports cleanly and
    then mis-tokenises; see the docstring.
    """
    import subprocess

    dest = os.path.join(_git_src(), _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"  [fish-s1] cloning {_REPO_URL} at {_COMMIT[:7]} into {dest}")
        # `--depth 1` cannot name an arbitrary commit, and the full history is
        # not worth the bandwidth, so fetch just the one object GitHub is
        # willing to serve by sha.
        subprocess.run(["git", "init", "-q", dest], check=True)
        subprocess.run(["git", "-C", dest, "remote", "add", "origin", _REPO_URL],
                       check=True)
        subprocess.run(
            ["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", _COMMIT],
            check=True,
        )
        subprocess.run(["git", "-C", dest, "checkout", "-q", _COMMIT], check=True)

    head = subprocess.run(
        ["git", "-C", dest, "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != _COMMIT:
        print(f"  [fish-s1] {dest} is at {head[:7]}, moving it to {_COMMIT[:7]}")
        subprocess.run(
            ["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", _COMMIT],
            check=True,
        )
        subprocess.run(["git", "-C", dest, "checkout", "-q", "--force", _COMMIT],
                       check=True)

    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        raise RuntimeError(f"checked out {_REPO_URL} but {_CLONE_PROBE} is not in {dest}")
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return dest


def _load_audio(self, reference_audio, sr):
    """`ReferenceLoader.load_audio` without torchaudio. See the docstring."""
    import io

    import numpy as np
    import soundfile as sf
    import soxr

    source = (io.BytesIO(reference_audio)
              if isinstance(reference_audio, bytes) else reference_audio)
    samples, original_sr = sf.read(source, dtype="float32", always_2d=True)
    # Upstream averages the channels; `always_2d` makes that one expression.
    mono = samples.mean(axis=1)
    if int(original_sr) != int(sr):
        mono = soxr.resample(mono, int(original_sr), int(sr))
    if mono.size == 0:
        raise RuntimeError("the reference clip decoded to no samples")
    return np.ascontiguousarray(mono, dtype="float32")


def _patch() -> None:
    global _patched
    if _patched:
        return
    import torchaudio

    # `ReferenceLoader.__init__` picks a backend with
    # `torchaudio.list_audio_backends()`, removed in torchaudio 2.9. `main`
    # guards this call; the S1-era commit this row is pinned to does not, and
    # the AttributeError arrives as a crash during engine construction. The
    # answer it would have given is the one the patched `load_audio` ignores.
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]

    from fish_speech.inference_engine.reference_loader import ReferenceLoader

    ReferenceLoader.load_audio = _load_audio
    _patched = True


def _snapshot(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _compile_requested() -> bool:
    """Whether the caller wants `torch.compile`, read straight from the env.

    Read as a variable rather than imported from `axory.config`, because this
    recipe runs inside its own venv where the framework's own dependencies are
    not installed. The pool sets it on the worker's environment.
    """
    return os.getenv("AXORY_TORCH_COMPILE", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def load(hf_model_id: str, device: str):
    import torch

    _ensure_clone()
    _patch()

    from fish_speech.inference_engine import TTSInferenceEngine
    from fish_speech.models.dac.inference import load_model as load_decoder
    from fish_speech.models.text2semantic.inference import launch_thread_safe_queue

    target = device if str(device).startswith("cuda") else "cpu"
    precision = torch.bfloat16 if target != "cpu" else torch.float32
    snapshot = _snapshot(hf_model_id)

    # `torch.compile` on the decode step costs ~70 s of warmup on the first clip
    # and buys roughly 50% more tokens/sec after it. Which way that trades
    # depends on how long the instance lives, and only the caller knows: the
    # smoke ladder spawns a fresh pool per rung and would pay the warmup at
    # every one, while the production run spawns once and generates for hours.
    # `axory run` sets the variable; `axory smoke` does not.
    compiling = _compile_requested()
    llama_queue = launch_thread_safe_queue(
        checkpoint_path=snapshot,
        device=target,
        precision=precision,
        compile=compiling,
    )
    # The codec is a separate `codec.pth` in the same snapshot, instantiated
    # from a hydra config that lives in the checkout rather than the repo.
    decoder = load_decoder(
        config_name="modded_dac_vq",
        checkpoint_path=os.path.join(snapshot, "codec.pth"),
        device=target,
    )
    engine = TTSInferenceEngine(
        llama_queue=llama_queue,
        decoder_model=decoder,
        precision=precision,
        compile=compiling,
    )

    # Read rather than hard-coded as 44100: `inference()` reads it the same way
    # to label its own output, and a future codec at another rate should not be
    # written under the wrong one.
    rate = getattr(getattr(decoder, "spec_transform", None), "sample_rate", None)
    if rate is None:
        rate = decoder.sample_rate
    return _Runtime(engine, rate)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

    _language(language)
    audio, ref_text = runtime.reference(_reference_for(voice_id))

    request = ServeTTSRequest(
        text=text,
        references=[ServeReferenceAudio(audio=audio, text=ref_text)],
        format="wav",
        streaming=False,
        # Keyed by sha256 of the reference bytes, so the VQ encode of a given
        # speaker is paid once per worker rather than once per clip.
        use_memory_cache="on",
        # Deliberately unseeded: `set_seed` is only called when this is set, and
        # a dataset wants the variation between clips.
        seed=None,
        # Upstream's number/date expansion, which its own note says is what
        # keeps English and Chinese stable around digits.
        normalize=True,
        max_new_tokens=_MAX_NEW_TOKENS,
        top_p=_TOP_P,
        repetition_penalty=_REPETITION_PENALTY,
        temperature=_TEMPERATURE,
        chunk_length=_CHUNK_LENGTH,
    )

    final = None
    for result in runtime.engine.inference(request):
        if result.code == "error":
            raise RuntimeError(f"fish-speech failed on this text: {result.error}")
        if result.code == "final":
            final = result
    if final is None or final.audio is None:
        raise RuntimeError("fish-speech returned no final segment for this text")

    rate, wav = final.audio
    samples = np.asarray(wav, dtype="float32").squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("fish-speech produced no audio for this text")
    sf.write(out_wav, samples, int(rate))
    return int(rate)
