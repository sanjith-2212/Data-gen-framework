"""Voxtral 4B TTS — nine languages, twenty preset voices, through vLLM-Omni.

The catalog had this row pointed at `mistralai/Voxtral-Mini-3B-2507` and marked
"Voxtral is audio-understanding, not TTS". That was true of the checkpoint it
named and not of the row: `mistralai/Voxtral-4B-TTS-2603` is a real TTS model —
a Ministral-3-3B backbone with a flow-matching audio decoder, 24 kHz out, nine
languages (en, fr, es, pt, it, nl, de, ar, hi) and ungated weights. It is the
largest single row left in the sheet, so it is worth the environment it costs.

PRESETS ONLY — CLONING IS NOT IN THE OPEN WEIGHTS. This was written for
reference cloning first, because the offline example takes a `--ref-audio` and
`SpeechRequest` takes `ref_audio=<bytes>`. Both work right up to the forward
pass, where the audio tokenizer says so itself:

    RuntimeError: encode_waveforms requires encoder weights which are not
    available in the open-source checkpoint.

The published `consolidated.safetensors` carries the codec *decoder* and the 20
`voice_embedding/*.pt` files, and not the encoder that would turn a new clip
into a speaker embedding — which is what the model card means by "for voice
customization, visit our AI Studio". So this row is preset-voiced, and the
catalog says `voice="preset"` for a reason that is now documented rather than
assumed. One upside: unlike every cloning row, it needs no MLAAD reference, so
none of its nine languages can be lost to a missing reference speaker.

THE FAST PATH. `library_name: vllm`, and the only supported runtime is
`vllm-omni` — no `transformers` class, no standalone SDK. That makes this the
second row in the run (with Maya1) that actually takes the sheet's recommended
vLLM acceleration rather than merely being listed for it. The pipeline is two
vLLM stages joined by a shared-memory connector: stage 0 is the autoregressive
LM emitting audio tokens, stage 1 the codec decoder.
`vllm_omni/deploy/voxtral_tts.yaml` ships with the package and is auto-selected
from the model type, so no config is passed and none is second-guessed: its
sampling defaults (greedy at stage 0, `cfg_alpha=1.2`, seed 42) are what
Mistral and the vLLM-Omni team benchmarked, and `sampling_params_list=None`
resolves to exactly them.

VERSIONS ARE A PAIR, NOT TWO CHOICES. vllm-omni does not declare a dependency
on vllm, and the two ship matching minor versions — the 0.26.0 tree's
quickstart says `vllm==0.26.0`. They are pinned together for that reason.
vllm's own `torch==2.11.0` pin is left alone: PyPI's 2.11.0 wheel carries
`sm_120`, so `repair_torch_for_host` finds nothing to fix, which matters more
than usual here — swapping torch under vLLM would leave its compiled `_C`
extension linked against an ABI that is no longer installed.

ONE INSTANCE PER GPU, BATCHED INSIDE IT. The deploy config asks for 0.8 + 0.1
of a card across the two stages, so the parallelism ladder will find exactly one
instance per GPU. That is not the loss it looks like: vLLM batches continuously
inside the engine at `max_num_seqs: 32`, which is where this model's throughput
lives, and the published numbers show per-GPU throughput rising 12x from
concurrency 1 to 32. `synthesize_batch` is what reaches it — one
`engine.generate` call with N requests, which the scheduler runs concurrently
rather than one after another. Without it a "batch" is a Python loop and the
engine never sees more than one sequence at a time.

FIRST LOAD IS SLOW. Stage 0 runs with `enforce_eager: false`, so a cold start
pays for torch.compile and CUDA graph capture on top of an 8 GB download.
Minutes, not seconds; later loads hit the compile cache under `~/.cache/vllm`.

LICENSE. The weights and the shipped reference voices are CC BY-NC 4.0 —
non-commercial. Every other row in this run is more permissive, and this one is
worth knowing about before the corpus is distributed.
"""
PIP_PACKAGES = [
    "vllm==0.26.0",
    "vllm-omni==0.26.0",
    "mistral-common[audio]>=1.11.5",
    "soundfile",
    "numpy",
    # flashinfer ships its kernels as source and builds them on first use with
    # ninja + nvcc. nvcc is on the host (CUDA 13.2); ninja is not, and its
    # absence surfaces as a bare `FileNotFoundError: 'ninja'` from inside a
    # vLLM engine-core subprocess whose real traceback the parent never sees.
    # See the PATH note in `load` — a pip-installed ninja lands in the venv's
    # `bin/`, which running `venv/bin/python` does not itself put on PATH.
    "ninja",
]

ISOLATED_ENV = True

# vllm-omni allows >=3.10,<3.14 and type-checks against 3.12; vllm's wheels are
# best covered there too.
PYTHON_VERSION = "3.12"

SOURCE_CLONES = []


import hashlib
import os
import sys

_WEIGHTS_REPO = "mistralai/Voxtral-4B-TTS-2603"

# Hard-coded throughout vllm-omni's Voxtral path and in the model card.
_SAMPLE_RATE = 24000

# The twenty `voice_embedding/*.pt` files in the repo, grouped by the language
# each was recorded in. English has no `en_*` prefix upstream — the four
# style-named voices (casual/cheerful/neutral) are the English set.
_VOICES = {
    "en": ("neutral_female", "neutral_male", "casual_female", "casual_male",
           "cheerful_female"),
    "fr": ("fr_female", "fr_male"),
    "es": ("es_female", "es_male"),
    "pt": ("pt_female", "pt_male"),
    "it": ("it_female", "it_male"),
    "nl": ("nl_female", "nl_male"),
    "de": ("de_female", "de_male"),
    "hi": ("hi_female", "hi_male"),
    # The only language with a single voice, and no female counterpart shipped.
    "ar": ("ar_male",),
}

_SUPPORTED = set(_VOICES)
_ALL_VOICES = {name for names in _VOICES.values() for name in names}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# `voxtral_tts.yaml` runs stage 0 at `max_num_seqs: 32`, so a larger batch would
# not be more concurrent — the extra requests would queue inside the engine
# while the whole call is still charged to one round trip. 32 is that ceiling,
# and it is also the top rung of the smoke ladder.
MAX_BATCH = 32


class _Runtime:
    def __init__(self, engine, tokenizer):
        self.engine = engine
        self.tokenizer = tokenizer
        self.rate = _SAMPLE_RATE


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs on CPU convolutions at >=128 channels.
    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO
    if "TTS" not in repo:
        # `Voxtral-Mini-3B-2507` and friends are the audio-understanding models
        # and have no speech decoder; loading one would fail deep inside the
        # engine with something far less legible than this.
        raise RuntimeError(
            f"{repo} is a Voxtral audio-understanding checkpoint, not "
            f"Voxtral TTS — this recipe wants {_WEIGHTS_REPO}"
        )

    # vLLM's engine core runs in child processes. This recipe is already inside
    # `tts_env_worker`, which has a CUDA context, so fork would inherit it and
    # deadlock; spawn is vLLM's default on CUDA but is stated here rather than
    # assumed.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # The pool gives each worker one visible card, so vLLM's "0" in the deploy
    # config is the right physical device by construction.

    # Torch's own top-k/top-p sampler instead of flashinfer's. vLLM prefers
    # flashinfer, which JIT-compiles the kernel during the memory profiling run
    # at engine start — several minutes of nvcc on a cold cache, inside a
    # subprocess, for a sampler nowhere near the bottleneck of a 2000-token
    # decode. The native path is microseconds slower per step and cannot fail
    # to build.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    # Anything that *does* still JIT needs to find ninja. It is installed into
    # this venv, but `venv/bin/python` alone does not put `venv/bin` on PATH.
    venv_bin = os.path.dirname(sys.executable)
    if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from vllm_omni.entrypoints.omni import Omni

    tokenizer = MistralTokenizer.from_hf_hub(repo)

    # No `deploy_config`: vllm-omni resolves `voxtral_tts.yaml` from the model
    # type, and that file is the configuration Mistral and the vLLM-Omni team
    # verified. Overriding it here would be guessing against measurement.
    engine = Omni(model=repo)

    return _Runtime(engine, tokenizer)


def _voice_for(code: str, text: str, voice_id: str) -> str:
    """The preset to speak with.

    An explicit `voice_id` wins if it is a real preset for this language.
    Otherwise the pick is hashed from the text, following the same reasoning as
    the other preset recipes here: a resume, a retry and a re-run all give the
    same clip the same voice, and the distribution only has to be even.
    """
    options = _VOICES[code]
    wanted = (voice_id or "").strip()
    if wanted in options:
        return wanted
    if wanted and wanted.lower() not in _UNSPECIFIED and not os.path.exists(wanted):
        if wanted in _ALL_VOICES:
            raise RuntimeError(
                f"{wanted!r} is a Voxtral preset but not a {code} one; "
                f"{code} has {', '.join(options)}"
            )
        raise RuntimeError(
            f"{wanted!r} is not a Voxtral preset voice — this checkpoint "
            f"cannot clone (see the recipe docstring); {code} has "
            f"{', '.join(options)}"
        )
    # A path lands here: the planner handed a reference clip to a model that
    # cannot use one. Fall through to the hash rather than fail the clip, but
    # say so, because the metadata's reference column will not mean what it
    # usually means for this row.
    if wanted and os.path.exists(wanted):
        print(f"  [voxtral] ignoring reference {os.path.basename(wanted)}: "
              "the open-source checkpoint has no speaker encoder")
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return options[digest[0] % len(options)]


def _request(runtime, text: str, voice_id: str, language: str) -> dict:
    """One engine request, or a raised error for text this row cannot speak."""
    from mistral_common.protocol.speech.request import SpeechRequest

    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"Voxtral TTS covers {', '.join(sorted(_SUPPORTED))}; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("Voxtral TTS was handed empty text")

    voice = _voice_for(code, body, voice_id)

    tokenized = runtime.tokenizer.instruct_tokenizer.encode_speech_request(
        SpeechRequest(input=body, voice=voice)
    )
    if not tokenized.tokens:
        raise RuntimeError(f"the Mistral tokenizer produced no tokens for {body[:60]!r}")

    return {
        "prompt_token_ids": tokenized.tokens,
        # The voice name travels beside the tokens: stage 0 looks the speaker
        # embedding up by name rather than receiving it as multimodal input.
        "additional_information": {"voice": [voice]},
    }


def _write(output, out_wav: str, chars: int, rate: int) -> None:
    """Turn one engine output into a file, or say why it could not be one."""
    import numpy as np
    import soundfile as sf

    produced = (getattr(output, "multimodal_output", None) or {}).get("audio")
    if produced is None:
        raise RuntimeError("Voxtral TTS returned an output with no audio")
    if isinstance(produced, (list, tuple)):
        produced = produced[0]

    samples = np.asarray(
        produced.float().detach().cpu().numpy() if hasattr(produced, "detach") else produced,
        dtype=np.float32,
    ).squeeze()
    if samples.ndim > 1:
        samples = samples[0]
    if samples.size < rate // 20:
        raise RuntimeError(
            f"Voxtral TTS returned {samples.size} samples for {chars} characters"
        )

    sf.write(out_wav, samples, rate)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("Voxtral TTS wrote no usable audio")


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    request = _request(runtime, text, voice_id, language)

    # `None` resolves to the deploy config's per-stage defaults.
    outputs = runtime.engine.generate([request], None, use_tqdm=False)
    if not outputs:
        raise RuntimeError("Voxtral TTS returned no output for a single request")

    _write(outputs[0], out_wav, len(text.strip()), runtime.rate)
    return runtime.rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    """Submit the whole list to the engine at once.

    Two failure modes are kept apart deliberately. Tokenizing is cheap and
    local, so a text this row cannot speak — wrong language, empty — is caught
    before anything is submitted and costs only itself; the rest of the batch
    still goes to the engine. A decode that comes back empty likewise fails one
    clip. Only a batch in which *nothing* came out raises, which preserves the
    single-clip contract: `synthesize` is not this function, but a caller that
    hands it one text gets an exception rather than a silent skip either way.
    """
    texts = list(texts)
    out_wavs = list(out_wavs)
    voices = list(voice_ids or ["default"] * len(texts))
    langs = list(languages or ["Auto"] * len(texts))

    rates = [None] * len(texts)
    first_error = ""
    requests = []
    # Index into `texts` for each submitted request; the engine returns outputs
    # in submission order, and a skipped text must not shift the alignment.
    slots = []
    for index, text in enumerate(texts):
        try:
            requests.append(_request(runtime, text, voices[index], langs[index]))
            slots.append(index)
        except Exception as exc:
            first_error = first_error or f"{type(exc).__name__}: {exc}"

    if requests:
        outputs = runtime.engine.generate(requests, None, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError(
                f"Voxtral TTS returned {len(outputs)} outputs for "
                f"{len(requests)} requests"
            )
        for output, index in zip(outputs, slots):
            try:
                _write(output, out_wavs[index], len(texts[index].strip()),
                       runtime.rate)
                rates[index] = runtime.rate
            except Exception as exc:
                first_error = first_error or f"{type(exc).__name__}: {exc}"

    if not any(rates):
        raise RuntimeError(first_error or "Voxtral TTS produced no audio")
    return rates
