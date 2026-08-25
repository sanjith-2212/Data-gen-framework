"""CosyVoice 1 / 2 / 3 — one hand-written recipe for all three generations.

155.7 of the run's hours sit on these three catalog rows and every automated
pass lost all of them the same way, to `ModuleNotFoundError: No module named
'matcha'`. The cause was not in the recipe at all: CosyVoice keeps its flow
decoder's building blocks in a git *submodule* at `third_party/Matcha-TTS`, and
`clone_source_repo` used to clone `--depth 1` with no `--recurse-submodules`, so
the checkout looked complete and that one directory was empty. Both halves of
that are fixed in `hf_tts_solver` now — the clone recurses, existing clones get
repaired by `_init_submodules`, and `source_clone_dirs()` puts each
`third_party/*` child on the worker's path, because `matcha` is imported by bare
name and the clone root is not enough.

WHAT THIS RECIPE STILL HAS TO DO ITSELF, none of it guessable from the card:

*   `CosyVoice(model_dir)` wants a *local directory*, not a Hub id, and the
    fallback for a non-existent path is `modelscope.snapshot_download` — which
    would fetch from ModelScope under a different id and ignore `HF_TOKEN`
    entirely. The Hub snapshot is downloaded here and the directory handed over.

*   Which of the three classes to build is decided by which YAML the snapshot
    contains, not by the repo id. Each constructor asserts on the model type it
    finds, so guessing from the name and getting it wrong is a hard failure, and
    the catalog lists two candidate ids per row. `cosyvoice3.yaml` first, then
    `cosyvoice2.yaml`, then `cosyvoice.yaml`; v3 subclasses v2 subclasses v1, so
    the most specific has to be tested first.

*   `inference_cross_lingual` is the entry point, not `inference_zero_shot`.
    Both clone from a reference clip, but zero-shot additionally requires the
    clip's *transcript* and warns — then degrades — when the text to speak is
    shorter than the prompt, which at an average clip of five seconds is most of
    what we generate. Cross-lingual drops the prompt text from the LLM input
    (`frontend_cross_lingual` deletes `prompt_text` and `llm_prompt_speech_token`
    outright) and keeps the speaker embedding and flow prompt, which is exactly
    "this voice, unrelated words". It is also why these rows do not need
    `needs_ref_text`, unlike Dia, F5-TTS and MOSS.

*   The three generations take the *same* method but not the same text. v3
    needs a system prompt in front of it and collapses to three mel frames
    without one; v1 and v2 need nothing, and v1 is actively destroyed by the
    `<|en|>` tag its own examples use. Neither is a subtle quality loss — both
    are total. See `_prepare_text`.

*   Every `inference_*` is a *generator*, and with `stream=False` it still
    yields once per sentence of the normalised split. Taking `next()` would
    silently truncate anything the frontend split in two, so the fragments are
    concatenated.

*   The reference is passed as a **path**, not as the `prompt_speech_16k` tensor
    every tutorial for this model shows. The checkout that carries CosyVoice3
    moved loading inside the frontend; see `_prompt` for what that costs and why
    it is not worked around. The output is at `cosyvoice.sample_rate` —
    22.05 kHz for v1, 24 kHz for v2 and v3 — which is why the sample rate is
    read off the instance rather than written down here.

WHY THE PINS. `diffusers==0.29.0` is not conservatism: `matcha`'s transformer
imports `LoRACompatibleLinear` from `diffusers.models.lora`, which 0.30 removed,
so a newer diffusers fails at import. `transformers==4.51.3` is the version the
project pins and the one its Qwen-based v2/v3 LLM was written against. torch and
torchaudio are deliberately *not* pinned to the repo's `2.3.1` — that build has
no sm_120 kernels and cannot run on this host at all; `tts_env` installs a
current one and `repair_torch_for_host` keeps it right.

Left out of `PIP_PACKAGES` on purpose: `deepspeed` (training only),
`tensorrt`/`vllm` (imported inside `load_trt`/`load_vllm`, which are off), and
`wetext`. That last one is the only judgement call — it is the
text normaliser the frontend prefers, but `CosyVoiceFrontEnd.__init__` wraps the
import in a try/except and falls back, and the alternative is a pynini build in
every worker env for normalisation our corpus text has largely had already.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "soundfile",
    "librosa",
    "einops",
    "inflect",
    "tiktoken",
    "tqdm",
    "omegaconf",
    "rich",
    "hydra-core",
    "lightning",
    "hyperpyyaml",
    "modelscope",
    "onnxruntime-gpu",
    "openai-whisper",
    "conformer",
    "x-transformers",
    # The three unconditional imports at the top of
    # `third_party/Matcha-TTS/matcha/utils/utils.py`, which
    # `cosyvoice.flow.flow_matching` pulls in transitively. None of them is used
    # by anything on an inference path — they are there for a checkpoint
    # downloader and a training-time plot helper — but the import is at module
    # scope, so a missing one is fatal. They surfaced one per pass, each time as
    # the same `ErrorDuringImport: problem in cosyvoice.flow.flow_matching` with
    # a different name in it: `gdown` in pass 3, `matplotlib` in pass 6, `wget`
    # immediately after. Listed together now rather than waiting for a fourth
    # round; `matcha/utils/utils.py` imports nothing else that pip does not
    # already bring in. Patching the vendored file instead would be smaller on
    # disk and much harder to explain to the next person.
    "gdown",
    "matplotlib",
    "wget",
    # `cosyvoice/dataset/processor.py`, which the hyperpyyaml config imports by
    # name while it is being *parsed* — the data-pipeline callables are
    # constructed as part of the config object, so "training only" was the wrong
    # read and cost pass 7 all three rows on `No module named 'pyarrow'`. Its
    # module-scope imports are `pyarrow.parquet` and `pyworld`; everything else
    # in that file is already here.
    "pyarrow",
    "pyworld",
    # `pyworld/__init__.py` does `import pkg_resources` to read its own version,
    # and pyworld 0.3.5 is the newest release there is, so there is no version of
    # it that does not. `pkg_resources` ships inside setuptools and setuptools 84
    # — what a fresh venv bootstraps to — has finally deleted it. Hence a *ceiling*
    # rather than a bare name: pass 8 added `setuptools`, `_satisfied()` saw the
    # 84 that was already there and installed nothing, and pass 9 failed on the
    # identical line. Capped below 81, the first release to deprecate the module,
    # because that is the last version certain to still carry it.
    "setuptools<81",
    # See "WHY THE PINS" above — both of these are load-bearing.
    "diffusers==0.29.0",
    "transformers==4.51.3",
]

# `transformers==4.51.3` and `diffusers==0.29.0` cannot go in the shared venv,
# which is on 5.x for vLLM and refuses protected-package downgrades.
ISOLATED_ENV = True

import os
import sys

# Filenames that identify a snapshot's generation, most specific first: v3
# subclasses v2 subclasses v1, and each constructor asserts on the model type,
# so the order matters.
_GENERATIONS = (
    ("cosyvoice3.yaml", "CosyVoice3"),
    ("cosyvoice2.yaml", "CosyVoice2"),
    ("cosyvoice.yaml", "CosyVoice"),
)

# What `load_wav` resamples the reference clip to. Fixed by the speech tokeniser
# and the campplus speaker encoder, not by the model's own output rate.
_PROMPT_SAMPLE_RATE = 16000

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, sample_rate, generation):
        self.model = model
        self.sample_rate = sample_rate
        # "CosyVoice", "CosyVoice2" or "CosyVoice3" — the three want the text
        # prefixed three different ways. See `_prepare_text`.
        self.generation = generation
        # Reference clips that have passed `_prompt`'s sample-rate check, so a
        # worker does not re-`sf.info` the same handful of files across
        # thousands of requests. Not a waveform cache — see `_prompt`.
        self.prompts: dict = {}


def _add_vendored_paths() -> None:
    """Put the CosyVoice checkout's `third_party/*` on `sys.path`.

    `source_clone_dirs()` already does this for every clone, and the isolated
    worker is started with those paths. This is the belt to that suspenders: a
    bare `python -c "import recipe; recipe.load(...)"` outside the pool — which
    is how these get debugged — has only the clone root, and the failure it
    produces (`No module named 'matcha'`) is the exact one that cost three
    resolve passes, so it is worth not being able to hit twice.
    """
    for entry in list(sys.path):
        vendored = os.path.join(entry, "third_party")
        if not os.path.isdir(vendored):
            continue
        for name in sorted(os.listdir(vendored)):
            child = os.path.join(vendored, name)
            if os.path.isdir(child) and child not in sys.path:
                sys.path.insert(0, child)


def _restore_torchaudio_load() -> None:
    """Give `torchaudio.load` back to soundfile.

    torchaudio 2.9 retired its own decoders: `load` now forwards to
    `load_with_torchcodec` and raises `ImportError: TorchCodec is required` if
    that package is absent — *including* when the caller passes
    `backend='soundfile'`, which `cosyvoice/utils/file_utils.py` does. The
    isolated env always gets the newest torchaudio, so every CosyVoice
    generation hits this; resolve pass 3 failed CosyVoice2 on it.

    Installing `torchcodec` would be the upstream answer and is the wrong one
    here: it ships compiled ops linked against one exact torch build, and
    `tts_env.repair_torch_for_host` swaps torch out from under this env
    afterwards to get an sm_120 wheel. A twenty-line shim over soundfile has no
    ABI to break. Only the two forms CosyVoice uses are supported — a path and
    a file-like object — and the defaults match torchaudio's
    (`channels_first=True`, `normalize=True`).

    `tts_env_worker` does this for every isolated recipe now, so in the pool
    this is a no-op. It stays because that worker is not in the picture when a
    recipe is loaded by hand to debug it, which is when a missing decoder is
    most confusing.
    """
    import torch
    import torchaudio

    if getattr(torchaudio.load, "__axory_shim__", False):
        return
    try:
        import torchcodec  # noqa: F401
        return
    except ImportError:
        pass

    def _load(uri, frame_offset=0, num_frames=-1, normalize=True,
              channels_first=True, **_ignored):
        import soundfile as sf

        with sf.SoundFile(uri) as handle:
            rate = handle.samplerate
            if frame_offset:
                handle.seek(frame_offset)
            frames = -1 if num_frames in (-1, None) else num_frames
            data = handle.read(frames=frames, dtype="float32" if normalize else "int32",
                               always_2d=True)
        tensor = torch.from_numpy(data)
        return (tensor.T.contiguous() if channels_first else tensor), rate

    _load.__axory_shim__ = True
    torchaudio.load = _load


def _snapshot(hf_model_id: str) -> str:
    """A local directory for this checkpoint, downloading it if need be."""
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
    _add_vendored_paths()
    _restore_torchaudio_load()

    from cosyvoice.cli import cosyvoice as cosyvoice_module

    model_dir = _snapshot(hf_model_id)
    for filename, class_name in _GENERATIONS:
        if os.path.isfile(os.path.join(model_dir, filename)):
            break
    else:
        raise RuntimeError(
            f"{hf_model_id} has none of "
            f"{', '.join(name for name, _ in _GENERATIONS)}; it is not a "
            "CosyVoice checkpoint this recipe can identify"
        )

    # fp16 only where there is a GPU to use it on: the constructors silently
    # turn it off without CUDA, and being explicit keeps the two paths readable.
    on_gpu = str(device).startswith("cuda")
    model = getattr(cosyvoice_module, class_name)(model_dir, fp16=on_gpu)
    return _Runtime(model, int(model.sample_rate), class_name)


def _prompt(runtime, voice_id: str):
    """The reference clip's *path*, or None when this call has no clip.

    A path, not a tensor, and this is the one thing about the calling convention
    that changed under us. The widely-documented CosyVoice API takes
    `prompt_speech_16k` — a waveform you loaded yourself with `load_wav` — and
    that is what this recipe used to pass. The checkout that carries CosyVoice3
    moved the loading inside the frontend: `frontend_zero_shot` now calls
    `load_wav(prompt_wav, ...)` itself, twice, at 16 kHz for the speech tokeniser
    and the campplus embedding and at 24 kHz for the flow features. Handing it a
    tensor gets `TypeError: Invalid file: tensor([[...]])` from inside
    `torchaudio.load`, which is what resolve pass 10 collected for all three
    rows.

    So there is nothing left to cache — the frontend re-reads and re-resamples
    the file on every call, and `runtime.prompts` now holds only the validation
    result. That is upstream's cost to pay; intercepting it would mean
    reimplementing three feature extractors to skip one small file read.

    The sample-rate floor is checked here rather than left to `load_wav`, whose
    own guard is a bare `assert` with the numbers the wrong way round in its
    message. Below 16 kHz the clip cannot feed the 24 kHz flow features at all.
    """
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    if not os.path.isfile(candidate):
        return None
    if candidate in runtime.prompts:
        return runtime.prompts[candidate]

    import soundfile as sf

    rate = int(sf.info(candidate).samplerate)
    if rate < _PROMPT_SAMPLE_RATE:
        raise RuntimeError(
            f"reference clip {candidate} is {rate} Hz; CosyVoice's frontend "
            f"resamples it up to 24 kHz and refuses anything below "
            f"{_PROMPT_SAMPLE_RATE} Hz"
        )
    runtime.prompts[candidate] = candidate
    return candidate


# NO `<|en|>` TAG FOR v1, despite upstream's own `example.py` putting one in
# front of every cross-lingual call on `CosyVoice-300M`. Tried, measured, and
# reverted: with the tag this checkpoint returns 8.5 s of saturated flat signal
# (peak 0.950, rms 0.950 — the validator's `no_dynamic_range`), and without it
# the same probe returns usable English. The tag is presumably not in this
# checkpoint's `allowed_special`, so the tokeniser spells it out character by
# character and the LLM is asked to pronounce it. v1 infers the language from
# the characters on its own, which is what v2 relies on anyway.
#
# CosyVoice3 is an instruction-following model wearing a TTS interface. Every
# one of upstream's own CosyVoice3 examples — zero-shot, cross-lingual,
# fine-grained control, the Japanese one — puts a system prompt terminated by
# `<|endofprompt|>` in front of the text, and none of the v1 or v2 examples
# does. Omitting it does not degrade the output, it collapses it: resolve pass
# 11 got three mel frames back and died inside the vocoder on
# "Calculated padded input size per channel: (3). Kernel size: (4)" — the f0
# predictor's kernel is wider than the entire utterance the LLM produced.
#
# This is the neutral prompt from the examples. `inference_instruct2` is where
# style directions belong, and this row does not use it.
_V3_SYSTEM_PROMPT = "You are a helpful assistant.<|endofprompt|>"


def _prepare_text(runtime, text: str, language: str) -> str:
    """The text with whatever prefix this generation's cross-lingual mode needs.

    `language` is unused and stays in the signature because the question "does
    this generation need a language tag?" is the first thing anyone reads this
    function to answer. It does not — see the comment above `_V3_SYSTEM_PROMPT`
    for v1, and v2 and v3 both infer the language from the characters.
    """
    del language
    if runtime.generation == "CosyVoice3":
        return _V3_SYSTEM_PROMPT + text
    # v1 and v2: plain text, per upstream's examples and per measurement.
    return text


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    prompt = _prompt(runtime, voice_id)
    if prompt is None:
        raise RuntimeError(
            "CosyVoice speaks in a cloned voice; voice_id was "
            f"{voice_id!r}, which is not a readable file"
        )

    with torch.inference_mode():
        # Concatenated, not `next(...)`: one yield per sentence of the
        # frontend's split, and a two-sentence clip would otherwise lose half.
        fragments = [
            output["tts_speech"]
            for output in runtime.model.inference_cross_lingual(
                _prepare_text(runtime, text, language), prompt, stream=False,
            )
        ]
    if not fragments:
        raise RuntimeError("CosyVoice returned no audio")

    samples = torch.cat(fragments, dim=1)[0].float().cpu().numpy()
    if samples.size == 0:
        raise RuntimeError("CosyVoice produced an empty waveform")
    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
