"""LuxTTS — a 4-step distillation of ZipVoice with a 48 kHz vocoder bolted on.

The Hub repo is weights (`model.pt`, `config.json`, `tokens.txt`, the two ONNX
graphs for the CPU path, and a `vocoder/` directory); the code is the GitHub
checkout, driven through `zipvoice.luxvoice.LuxTTS`. Two clones are needed, not
one: the vocoder class is `linacodec.vocoder.vocos.Vocos` from a *second*
unpackaged repo that is not on PyPI, and `modeling_utils` imports it at module
scope, so a missing LinaCodec is an ImportError before the first weight loads.

SOURCE_CLONES IS NOT OPTIONAL HERE. LuxTTS's top-level package is called
`zipvoice` — it is a fork and kept the name — and `.cache/git_src` also holds
the real `k2-fsa/ZipVoice`, whose package is also called `zipvoice` and does not
contain `luxvoice`. Whichever sorts last on `sys.path` wins, so both rows
declare their own checkout and neither is left to chance.

ZERO-SHOT CLONING ONLY, AND NO WHISPER. The catalog inherited `voice="preset"`
from the sheet; there are no presets in this checkpoint, only `encode_prompt`.
Worse for us, `process_audio` does not take a reference transcript at all — it
runs `openai/whisper-base` over the prompt to recover one, in every worker, on
every distinct clip. The transcript is already sitting in the `.txt` sidecar, so
`transformers.pipeline` is replaced before construction with something that
hands back the sidecar text. That removes a 145 MB download, a second model in
VRAM, and an ASR pass per reference, and it makes the prompt tokens exactly
right instead of approximately right — whisper-base drops punctuation and
mangles names, and the prompt tokens are what the flow matcher conditions on.

Because the transcript now comes from the caller rather than from the audio, the
two must describe the same span. `encode_prompt(duration=5)` would silently keep
the first five seconds of the clip while the tokens still described all eleven,
which is the one way to make a supplied transcript worse than a guessed one. The
duration is therefore set past this corpus's ceiling and clips longer than that
are rejected rather than cut.

THE 1.3x IS UPSTREAM'S, AND IT STAYS. `generate()` opens with
`speed = speed * 1.3` before anything else, unconditionally, so `speed=1.0`
means 1.3. Unlike its SILMA-TTS cousin — where an identical-looking multiplier
turned out to be a regex typo firing on the wrong branch — this one is on the
only code path there is: the README example, the Colab and the Spaces demo all
inherit it, so every LuxTTS sample anyone has ever heard carries it. It is
compensation for the distilled duration predictor running long, not a bug, and
undoing it would make this row the only model in the run that does not sound
like itself. `_SPEED` is where to change one's mind.

THE OUTPUT LEVEL MATCH IS DROPPED. `generate()` ends with

    if prompt_rms < target_rms: wav = wav * (prompt_rms / target_rms)

which exists so a cloned clip sits at the same loudness as its prompt — sensible
when you are splicing the two together, pointless here, where every clip is
peak-normalised downstream and nothing is ever concatenated with the reference.
It is also a hazard: MLAAD references run quiet (0.007 RMS is normal), and
0.007/0.1 is a 23 dB cut that can push a perfectly good clip under
`audio.SILENCE_RMS_FLOOR` and get it rejected as silence. The prompt's measured
RMS is replaced with the target so the branch does not fire; nothing about
synthesis changes, only a scalar gain after the vocoder.

English only. The tokenizer is Emilia's — English via espeak, Chinese via
pinyin, and for anything else `texts_to_tokens` logs a warning, skips the
segment and returns an empty token list, which reaches the model as a silent
zero-length prompt rather than an error. LuxTTS is documented and distilled for
English; the token list is checked before synthesis so that if this is ever
wrong it fails loudly.

Output is 48 kHz on both vocoder branches — `return_smooth=False` takes the
crossover of the 24 kHz and 48 kHz heads, `True` takes the 24 kHz head resampled
— which is the headline feature of the row and the reason it is worth the two
clones.
"""
# `piper-phonemize` is the compiled espeak binding `EmiliaTokenizer.tokenize_EN`
# needs; upstream's `requirements.txt` gets it from icefall's find-links page,
# which the spec sanitiser (rightly) will not pass through, but 1.1.0 on PyPI
# ships the same `phonemize_espeak` with manylinux wheels for cp310-cp312.
# `onnxruntime` is not optional despite this recipe never touching the CPU path:
# `luxvoice` imports `generate_cpu` from `zipvoice.onnx_modeling` at module
# scope. `jsonargparse` and `pyyaml` are LinaCodec's, pulled in by its
# `__init__`. `lhotse` is here for one call to `fix_random_seed`, imported at
# module scope by both of those. Neither clone is listed as a `git+` spec: uv
# would succeed in building LinaCodec, whose `pyproject.toml` pins torch to the
# cu126 index, and cu126 has no sm_120 kernels for this host.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy<2",
    "lhotse",
    "huggingface_hub",
    "safetensors",
    "vocos",
    "pydub",
    "onnxruntime",
    "librosa",
    "soundfile",
    "transformers<=4.57.6",
    "cn2an",
    "inflect",
    "jieba",
    "piper-phonemize",
    "pypinyin",
    "jsonargparse",
    "pyyaml",
    "tqdm",
    "setuptools<81",
    # Not training scaffolding, unfortunately: `zipvoice/utils/common.py` does
    # `from torch.utils.tensorboard import SummaryWriter` at module scope, and
    # `zipvoice.models.zipvoice` imports that module, so the inference path
    # cannot be reached without it.
    "tensorboard",
]

# `transformers<=4.57.6` and `numpy<2` are both real pins and neither belongs in
# the shared venv.
ISOLATED_ENV = True

# `piper-phonemize` 1.1.0 publishes cp310/cp311/cp312 manylinux wheels and no
# sdist worth building; 3.10 is what the icefall wheels target too.
PYTHON_VERSION = "3.10"

# Mandatory, not tidiness — see the docstring. LinaCodec is src-layout, which
# `source_clone_dirs` already handles.
SOURCE_CLONES = ["LuxTTS", "LinaCodec"]


import io
import os
import sys
from collections import OrderedDict
from contextlib import redirect_stdout

_WEIGHTS_REPO = "YatharthS/LuxTTS"

_LUX_URL = "https://github.com/ysharma3501/LuxTTS.git"
_LUX_NAME = "LuxTTS"
_LUX_PROBE = os.path.join("zipvoice", "luxvoice.py")

_LINA_URL = "https://github.com/ysharma3501/LinaCodec.git"
_LINA_NAME = "LinaCodec"
_LINA_PROBE = os.path.join("linacodec", "__init__.py")

# Both vocoder branches resample to 48 kHz; see `linacodec.vocoder.vocos.decode`.
_SAMPLE_RATE = 48000

_SUPPORTED = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# Past this corpus's 11 s ceiling, so `librosa.load(duration=...)` never cuts a
# clip out from under its transcript.
_MAX_REF_SEC = 12.0

# Upstream's tip: "please use at minimum a 3 second audio file for voice
# cloning". Shorter references are the usual cause of a clone that drifts.
_MIN_REF_SEC = 2.0

# README defaults. `num_steps` 3-4 is the distillation's operating point;
# `t_shift` 0.5 is `luxvoice`'s own default and trades the README's suggested
# 0.9 for lower WER, which is the right side of that trade for a corpus that
# gets checked rather than listened to.
_NUM_STEPS = 4
_GUIDANCE = 3.0
_T_SHIFT = 0.5

# 1.0 means 1.3 inside `generate()`. Deliberate; see the docstring.
_SPEED = 1.0

# `process_audio` boosts a prompt quieter than this before feature extraction.
# The README recommends 0.01 over the function default of 0.001, which only
# matters for quiet references — which is most of them.
_PROMPT_RMS = 0.01

# `generate`'s own `target_rms`. Handing this back as the prompt's RMS is what
# disables the output attenuation.
_TARGET_RMS = 0.1

_REF_CACHE_SIZE = 8


class _Sidecar:
    """Stands in for the whisper pipeline `load_models_gpu` would build.

    `process_audio` calls `transcriber(wav)["text"]` and has no parameter for a
    transcript we already have. Rather than patch the function — it is called
    through `LuxTTS.encode_prompt` with positional arguments — the pipeline
    factory is replaced so that the object bound to `self.transcriber` is this,
    and `synthesize` fills in the text just before the call.
    """

    def __init__(self):
        self.text = ""

    def __call__(self, audio, *args, **kwargs):
        if not self.text:
            raise RuntimeError(
                "LuxTTS asked for a transcript of its reference clip and none "
                "was set; the .txt sidecar was missing or empty. Upstream would "
                "load whisper-base here"
            )
        return {"text": self.text}


class _Runtime:
    def __init__(self, tts, transcriber):
        self.tts = tts
        self.transcriber = transcriber
        self.rate = _SAMPLE_RATE
        self.prompts: "OrderedDict[tuple, dict]" = OrderedDict()


def _git_src() -> str:
    """The directory the framework keeps its source checkouts in."""
    marker = "/git_src/"
    for entry in sys.path:
        if entry and marker in entry:
            return entry[: entry.index(marker) + len(marker) - 1]
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "axory_src")


def _ensure_clone(name: str, url: str, probe: str) -> None:
    """Make `probe` importable, cloning `url` if no path entry provides it.

    `SOURCE_CLONES` already puts both checkouts on the worker's path when they
    exist. This is the cold-start case: a fresh box, or a clone that was swept
    up with the rest of the disk between models.
    """
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, probe)):
            return
    dest = os.path.join(_git_src(), name)
    if not os.path.isfile(os.path.join(dest, probe)) and not os.path.isfile(
        os.path.join(dest, "src", probe)
    ):
        import subprocess

        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"  [luxtts] cloning {url} into {dest}")
        subprocess.run(
            ["git", "clone", "--depth", "1", url, dest],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    # src-layout first: LinaCodec keeps its package under `src/`, LuxTTS at the
    # root, and checking the deeper one first costs nothing.
    for candidate in (os.path.join(dest, "src"), dest):
        if os.path.isfile(os.path.join(candidate, probe)):
            sys.path.insert(0, candidate)
            return
    raise RuntimeError(f"cloned {url} but {probe} is not in {dest}")


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels.
    torch.backends.mkldnn.enabled = False

    _ensure_clone(_LINA_NAME, _LINA_URL, _LINA_PROBE)
    _ensure_clone(_LUX_NAME, _LUX_URL, _LUX_PROBE)

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO
    if repo != _WEIGHTS_REPO:
        # `LuxTTS.__init__` treats its default as "download from the Hub" and
        # anything else as a local directory, so a different Hub id would be
        # read as a path and fail on `{model_path}/tokens.txt`.
        print(f"  [luxtts] {repo} is not a local checkout; loading {_WEIGHTS_REPO}")
        repo = _WEIGHTS_REPO

    from zipvoice import modeling_utils

    if not os.path.isfile(os.path.join(os.path.dirname(modeling_utils.__file__),
                                       "luxvoice.py")):
        # The k2-fsa ZipVoice checkout won the path. Nothing below would make
        # sense; say which package was imported rather than fail on an attribute.
        raise RuntimeError(
            "the `zipvoice` package on this worker's path is not LuxTTS's fork "
            f"({modeling_utils.__file__}); SOURCE_CLONES did not take effect"
        )

    # `load_models_gpu` does `torch.device(device, 0)`, which raises on an
    # already-indexed string: "type (string) must not include an index because
    # index was passed explicitly: cuda:0". The index it hard-codes is the right
    # one regardless — the pool gives each worker its own CUDA_VISIBLE_DEVICES,
    # so device 0 is the only device this process can see.
    target = str(device).split(":", 1)[0] or "cuda"

    transcriber = _Sidecar()
    original_pipeline = modeling_utils.pipeline
    modeling_utils.pipeline = lambda *a, **k: transcriber
    try:
        from zipvoice.luxvoice import LuxTTS

        tts = LuxTTS(_WEIGHTS_REPO, device=target)
    finally:
        modeling_utils.pipeline = original_pipeline

    if tts.transcriber is not transcriber:
        raise RuntimeError(
            "LuxTTS built its own transcriber despite the patch; a whisper "
            "model would be loaded per worker and the .txt sidecars ignored"
        )
    return _Runtime(tts, transcriber)


def _reference(voice_id: str) -> tuple:
    """(clip, transcript, seconds). All three, or a clear failure."""
    import soundfile as sf

    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED or not os.path.isfile(candidate):
        raise RuntimeError(
            "LuxTTS is zero-shot cloning only — the checkpoint has no preset "
            f"speakers — and voice_id was {voice_id!r}, which is not a readable clip"
        )
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            transcript = handle.read().strip()
    except OSError:
        transcript = ""
    if not transcript:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(candidate)}; LuxTTS would "
            "transcribe the clip itself with whisper-base, which is why this "
            "row is needs_ref_text"
        )

    info = sf.info(candidate)
    seconds = float(info.frames) / float(info.samplerate or 1)
    if seconds > _MAX_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is {seconds:.1f}s; "
            f"LuxTTS reads at most {_MAX_REF_SEC:.0f}s of it and the supplied "
            "transcript would then describe audio the model never sees"
        )
    if seconds < _MIN_REF_SEC:
        raise RuntimeError(
            f"reference {os.path.basename(candidate)} is only {seconds:.1f}s; "
            "upstream asks for at least 3s and short prompts clone badly"
        )
    return candidate, transcript, seconds


def _encode(runtime, clip: str, transcript: str):
    """`encode_prompt` with the sidecar transcript, memoised per worker."""
    import torch

    key = (os.path.realpath(clip), transcript)
    cached = runtime.prompts.get(key)
    if cached is not None:
        runtime.prompts.move_to_end(key)
        return cached

    runtime.transcriber.text = transcript
    chatter = io.StringIO()
    try:
        # `process_audio` prints the transcript it "recovered" on every call.
        with redirect_stdout(chatter):
            encoded = runtime.tts.encode_prompt(
                clip, duration=_MAX_REF_SEC, rms=_PROMPT_RMS
            )
    finally:
        runtime.transcriber.text = ""

    if not encoded["prompt_tokens"] or not encoded["prompt_tokens"][0]:
        raise RuntimeError(
            f"the reference transcript beside {os.path.basename(clip)} produced "
            "no tokens; the Emilia tokenizer only understands English and Chinese"
        )
    # Disable the post-vocoder level match — see the docstring. Keeping the key
    # in place matters: `generate_speech` unpacks `encode_dict.values()`.
    encoded["prompt_rms"] = torch.tensor(float(_TARGET_RMS))

    runtime.prompts[key] = encoded
    while len(runtime.prompts) > _REF_CACHE_SIZE:
        runtime.prompts.popitem(last=False)
    return encoded


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"LuxTTS is English only; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("LuxTTS was handed empty text")

    clip, transcript, _ = _reference(voice_id)
    encoded = _encode(runtime, clip, transcript)

    # Tokenise once up front. `texts_to_tokens` swallows its own failures with a
    # warning and returns [], which would reach the flow matcher as a
    # zero-length sequence and come back as noise rather than an exception.
    # Note it rewrites the list it is given, hence the throwaway copy.
    tokens = runtime.tts.tokenizer.texts_to_token_ids([body])
    if not tokens or not tokens[0]:
        raise RuntimeError(
            f"the Emilia tokenizer produced no tokens for {body[:60]!r}"
        )

    chatter = io.StringIO()
    try:
        with torch.inference_mode():
            with redirect_stdout(chatter):
                wav = runtime.tts.generate_speech(
                    body,
                    encoded,
                    num_steps=_NUM_STEPS,
                    guidance_scale=_GUIDANCE,
                    t_shift=_T_SHIFT,
                    speed=_SPEED,
                    return_smooth=False,
                )
    except Exception:
        tail = chatter.getvalue().strip().splitlines()[-20:]
        if tail:
            print("  [luxtts] output before the failure:\n    " + "\n    ".join(tail))
        raise

    samples = wav.detach().float().cpu().numpy().squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size < _SAMPLE_RATE // 20:
        raise RuntimeError(
            f"LuxTTS returned {samples.size} samples for {len(body)} characters"
        )
    sf.write(out_wav, samples, _SAMPLE_RATE)

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("LuxTTS wrote no usable audio")
    return _SAMPLE_RATE
