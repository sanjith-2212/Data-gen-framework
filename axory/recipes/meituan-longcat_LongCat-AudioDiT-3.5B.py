"""LongCat-AudioDiT-3.5B — hand-written recipe.

The repo is weights only: `config.json` says `model_type: audiodit`, and the
class that reads it lives in a GitHub checkout that is not on PyPI and has no
`setup.py`. So neither the pipeline nor the Auto* classes can see it, and with
the recipe-writing tier off nothing resolved. `audiodit` registers itself with
transformers on import, which is why the import is by bare name and has to
happen before `AudioDiTModel` is touched.

ISOLATED ENV, NOT THE SHARED ONE. `config.json` records
`transformers_version: 5.3.0` and upstream's `requirements.txt` pins
`transformers>=5.3.0`; the shared venv is on the release the rest of the
catalog needs. One venv is cheaper than moving 80 other models.

NO `synthesize_batch`. `forward` takes a single scalar `duration` and a single
scalar `prompt_dur` for the whole call and pads every item to it, so a batch of
mixed-length clips would be a batch of one length — every clip stretched or
truncated to whatever the first one wanted. Grouping by (duration, reference)
would fragment straight back to one item per call, because the duration is
estimated per clip from its own text. This is a 16-step non-autoregressive ODE
rather than a token loop, so instance parallelism is the lever that applies.

DURATION. There is no stop token and no length predictor: the caller says how
many latent frames to generate, and the model fills exactly that many. Upstream
estimates it from a per-character rate and then scales by how much slower the
reference speaker actually is than that estimate, which is the only signal
available about pace. Getting this wrong is not a subtle quality loss — too
few frames truncates mid-word, too many pad the tail with babble — so the
arithmetic below is upstream's `inference.py`, transcribed rather than
reinvented. `utils.py` is not imported for it: that file sits at the checkout
root under a name eight other clones on this box also use.
"""
PIP_PACKAGES = [
    "transformers>=5.3.0",
    "torch>=2.0.0",
    "torchaudio>=2.0.0",
    "safetensors>=0.4.0",
    "librosa>=0.10.0",
    "soundfile>=0.12.0",
    "numpy>=1.24.0",
    "einops>=0.8.0",
]

# See the docstring: the transformers floor is incompatible with the shared venv.
ISOLATED_ENV = True

# Mandatory. `import audiodit` only resolves once this checkout is on the path,
# and `load` clones it on a cold start if it is not there yet.
SOURCE_CLONES = ["LongCat-AudioDiT"]


import hashlib
import os
import re
import sys

_REPO_URL = "https://github.com/meituan-longcat/LongCat-AudioDiT.git"
_CLONE_NAME = "LongCat-AudioDiT"
_CLONE_PROBE = os.path.join("audiodit", "modeling_audiodit.py")

# Upstream's inference defaults. `apg` is the adaptive projection guidance the
# paper introduces and the README uses for the cloning example; it is what the
# reported speaker-similarity numbers were measured with.
_STEPS = 16
_GUIDANCE_STRENGTH = 4.0
_GUIDANCE_METHOD = "apg"

# Upstream's per-character duration estimate, from `utils.approx_duration_from_text`.
_EN_SEC_PER_CHAR = 0.082
_ZH_SEC_PER_CHAR = 0.21

# The card and the catalog row agree: Mandarin and English. The text encoder is
# umt5-base and would happily tokenise anything, which is exactly the failure
# mode worth refusing — fluent-sounding audio in the wrong language, labelled as
# the right one.
_SUPPORTED = {"en", "zh"}
# The solver probes with language="Auto" before the planner has a slice in
# hand, so an unspecified language has to pass rather than raise.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# A reference longer than this is trimmed: it eats into the same frame budget as
# the speech being generated (`duration` is prompt + gen, capped at
# `max_wav_duration`), and past a few seconds it buys no extra speaker identity.
_MAX_REF_SEC = 15.0


class _Runtime:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.rate = int(model.config.sampling_rate)
        self.hop = int(model.config.latent_hop)
        self.max_sec = float(model.config.max_wav_duration)
        # Encoding a reference costs a VAE pass, and the planner rotates over a
        # handful of clips per language, so the same few paths come back over
        # and over.
        self._references = {}

    def reference(self, path):
        """(waveform (1, samples), prompt frames) for one reference clip."""
        if path not in self._references:
            import librosa
            import torch

            audio, _ = librosa.load(path, sr=self.rate, mono=True)
            audio = audio[: int(_MAX_REF_SEC * self.rate)]
            wav = torch.from_numpy(audio).unsqueeze(0)
            # `encode_prompt_audio` is what `forward` will call on this same
            # waveform; calling it here is how the frame count becomes known
            # before the budget that depends on it has to be chosen.
            with torch.no_grad():
                _, frames = self.model.encode_prompt_audio(wav.unsqueeze(0))
            self._references[path] = (wav, int(frames))
        return self._references[path]


def _git_src() -> str:
    """The directory the framework keeps its source checkouts in."""
    marker = "/git_src/"
    for entry in sys.path:
        if entry and marker in entry:
            return entry[: entry.index(marker) + len(marker) - 1]
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "axory_src")


def _ensure_clone() -> None:
    """Make `import audiodit` resolve, cloning the checkout if it is not there.

    `SOURCE_CLONES` already puts it on the worker's path when it exists; this is
    the cold-start case.
    """
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, _CLONE_PROBE)):
            return
    dest = os.path.join(_git_src(), _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        import subprocess

        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"  [longcat] cloning {_REPO_URL} into {dest}")
        subprocess.run(
            ["git", "clone", "--depth", "1", _REPO_URL, dest],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        raise RuntimeError(f"cloned {_REPO_URL} but {_CLONE_PROBE} is not in {dest}")
    sys.path.insert(0, dest)


def _normalise(text: str) -> str:
    """Upstream's `utils.normalize_text`, transcribed. See the docstring."""
    text = text.lower()
    text = re.sub(r'["“”‘’]', " ", text)
    return re.sub(r"\s+", " ", text)


def _approx_seconds(text: str, max_duration: float) -> float:
    """Upstream's `utils.approx_duration_from_text`, transcribed.

    Characters that are neither Han nor alphabetic — digits, punctuation — are
    counted at whichever of the two rates the rest of the string is mostly made
    of, which is upstream's way of not having a third rate for them.
    """
    stripped = re.sub(r"\s+", "", text)
    han = alpha = other = 0
    for char in stripped:
        if "一" <= char <= "鿿":
            han += 1
        elif char.isalpha():
            alpha += 1
        else:
            other += 1
    if han > alpha:
        han += other
    else:
        alpha += other
    return min(max_duration, han * _ZH_SEC_PER_CHAR + alpha * _EN_SEC_PER_CHAR)


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "LongCat-AudioDiT is a zero-shot cloner and needs a reference clip; "
            f"got voice_id={voice_id!r}"
        )
    return path


def _reference_text(path: str) -> str:
    """The reference transcript, from the `.txt` sidecar beside the clip.

    Mandatory: the prompt text is prepended to the text being synthesised and
    the model reads the pair as one utterance, so without it the model is told
    the reference audio says nothing and mispronounces its way out of the
    prompt. The catalog row is `needs_ref_text`, which is what keeps
    untranscribed clips from being chosen in the first place.
    """
    sidecar = os.path.splitext(path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"LongCat-AudioDiT needs the reference transcript and {path} has no "
            ".txt sidecar; the prompt text is prepended to the target text and "
            "the model reads the two as one utterance"
        )
    with open(sidecar, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise RuntimeError(f"the transcript beside {path} is empty")
    return text


def load(hf_model_id: str, device: str):
    import torch

    _ensure_clone()
    import audiodit  # noqa: F401  -- registers AudioDiTConfig/AudioDiTModel
    from audiodit import AudioDiTModel
    from transformers import AutoTokenizer

    # Upstream sets this before loading. The ODE calls the transformer with the
    # same shapes 16 times per clip but a different shape for every clip, so
    # autotuning would re-benchmark constantly and win nothing.
    torch.backends.cudnn.benchmark = False

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    model = AudioDiTModel.from_pretrained(hf_model_id).to(target)
    if target == "cuda":
        # Upstream runs the Wav-VAE in half precision and the DiT in fp32; the
        # comment in `inference.py` is "matching original", and the decoder is
        # numerically touchy enough not to argue with that.
        model.vae.to_half()
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder_model)
    return _Runtime(model, tokenizer, target)


def _check_language(language: str) -> None:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        return
    if requested[:2] not in _SUPPORTED:
        raise RuntimeError(
            f"LongCat-AudioDiT speaks {sorted(_SUPPORTED)} and was asked for "
            f"{language!r}"
        )


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    _check_language(language)
    reference = _reference_for(voice_id)
    prompt_text = _normalise(_reference_text(reference))
    target_text = _normalise(text)
    prompt_wav, prompt_frames = runtime.reference(reference)

    inputs = runtime.tokenizer(
        [f"{prompt_text} {target_text}"], padding="longest", return_tensors="pt",
    )

    prompt_sec = prompt_frames * runtime.hop / runtime.rate
    seconds = _approx_seconds(target_text, runtime.max_sec - prompt_sec)
    # How much slower the reference speaker actually is than the per-character
    # estimate, clamped to [1.0, 1.5]: a slow speaker needs a longer budget for
    # the same text, and a fast one is left alone because the estimate is
    # already generous.
    estimated_prompt = _approx_seconds(prompt_text, runtime.max_sec)
    if estimated_prompt > 0:
        seconds *= min(1.5, max(1.0, prompt_sec / estimated_prompt))
    frames = int(seconds * runtime.rate // runtime.hop) + prompt_frames
    frames = min(frames, int(runtime.max_sec * runtime.rate // runtime.hop))

    # Reproducible across resumes and retries, and derived from the text so the
    # same clip regenerates identically after a crash. This is a flow-matching
    # sampler seeded from `torch.randn`, so an unseeded run would give a
    # different voice realisation every time the same clip is retried.
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    torch.manual_seed(int.from_bytes(digest[:8], "big"))

    with torch.inference_mode():
        output = runtime.model(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            prompt_audio=prompt_wav.unsqueeze(0),
            duration=frames,
            steps=_STEPS,
            cfg_strength=_GUIDANCE_STRENGTH,
            guidance_method=_GUIDANCE_METHOD,
        )

    # `duration` counts prompt + generated frames, but `forward` slices the
    # prompt back off the latent before it decodes, so what comes out is the
    # generated speech alone and must not be trimmed again.
    samples = output.waveform.squeeze().detach().float().cpu().numpy()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("LongCat-AudioDiT produced no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate
