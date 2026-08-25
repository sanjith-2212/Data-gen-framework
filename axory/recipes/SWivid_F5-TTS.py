"""F5-TTS — hand-written recipe.

The generated attempts kept importing `f5_tts.inference`, which does not exist;
the package's public surface is `f5_tts.api.F5TTS`, and the checkpoint is
selected by a config *name* (`F5TTS_v1_Base`, one of six YAMLs shipped inside
the package) rather than by a Hub id. `F5TTS()` downloads `SWivid/F5-TTS`
itself, so `hf_model_id` has nowhere to go and is only checked here to keep an
unexpected repo from being silently ignored.

F5-TTS is cloning-only: `infer` requires a reference clip *and* its transcript,
because the model is trained to continue a prompt rather than to read from cold.
MLAAD's `pretrain-real/<lang>/meta.csv` carries those transcripts, and
`axory.refspeakers` writes each one into a `.txt` sidecar beside the clip it
downloads, so `ref_text` is read from there.

Passing `ref_text=""` is the documented fallback and is what this recipe used
before the sidecars existed: the package then loads Whisper and transcribes the
clip itself, caching the result on the audio's hash. That works, but it puts an
ASR model in every worker for something already known, and a mistranscription
feeds straight into the prompt. The sidecar is preferred and the fallback kept,
because a language whose manifest has no transcripts should degrade rather than
lose the model.

`infer` writes the WAV itself via `file_wave`, which is exactly the recipe
contract's output, so nothing here touches soundfile.
"""
PIP_PACKAGES = ["f5-tts"]

# f5-tts pins its own transformers, vocos and torchaudio; the shared venv is on
# transformers 5.x for vLLM and cannot host both.
ISOLATED_ENV = True

# The package's dependency set does not resolve on 3.12 (pydub and the vocos
# stack), and the published wheels stop at 3.11.
PYTHON_VERSION = "3.10"

import os

# Which of the shipped configs to instantiate. v1 Base is the current default
# and the one the 1.25M-step checkpoint on the Hub matches.
_MODEL_CONFIG = "F5TTS_v1_Base"

# Flow-matching steps. 32 is the package default; it is the main speed lever
# and the quality below it degrades audibly on short clips.
_NFE_STEP = 32

# The recipe protocol's "caller did not say" values, plus the probe's "default".
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


def load(hf_model_id: str, device: str):
    import torch
    from f5_tts.api import F5TTS

    torch.backends.mkldnn.enabled = False

    if hf_model_id and not hf_model_id.startswith("SWivid/"):
        print(f"  [f5-tts] ignoring {hf_model_id}; F5TTS loads SWivid/F5-TTS itself")
    return F5TTS(model=_MODEL_CONFIG, device=device)


def _reference(voice_id: str):
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    return candidate if os.path.isfile(candidate) else None


def _reference_text(path: str) -> str:
    """The clip's `.txt` sidecar, or "" to let the package transcribe it.

    Written without importing `axory`: recipes run in isolated virtualenvs
    where only their own `PIP_PACKAGES` are installed.
    """
    sidecar = os.path.splitext(path)[0] + ".txt"
    try:
        with open(sidecar, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    # `language` is unused: F5-TTS infers the language from the characters in
    # the text and takes no language argument.
    reference = _reference(voice_id)
    if reference is None:
        raise RuntimeError(
            "F5-TTS can only continue a reference prompt; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    runtime.infer(
        ref_file=reference,
        # The clip's own transcript when we have it; "" makes the package
        # transcribe the clip with Whisper and cache it. See the docstring.
        ref_text=_reference_text(reference),
        gen_text=text,
        nfe_step=_NFE_STEP,
        file_wave=out_wav,
        # `show_info` prints a progress banner per clip; at a clip a second
        # that is the whole log.
        show_info=lambda *_args, **_kwargs: None,
    )
    if not os.path.isfile(out_wav):
        raise RuntimeError("F5-TTS wrote no audio file")
    return int(runtime.target_sample_rate)
