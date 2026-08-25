"""SoulX-Podcast 1.7B — hand-written recipe, serving both catalog rows.

100.6 hours ride on this checkpoint (the catalog lists it twice, as "SoulX" and
"SoulX-Podcast", with the same `repo_id`) and every automated tier lost it for
the usual reason: the repo is a Qwen3 LLM *plus* a CosyVoice-style flow decoder,
a HiFT vocoder and a campplus speaker encoder, wired together by a
`soulxpodcast_config.json` that nothing in `transformers` reads. `Auto*` sees a
`qwen3` config and would happily load the language model on its own, which would
produce speech tokens and no audio at all.

The project is a GitHub checkout, not a PyPI package, so the code comes from
`.cache/git_src/SoulX-Podcast` — cloned for this recipe and named in
`SOURCE_CLONES`, because `soulxpodcast/utils/commons.py` and half a dozen other
bare top-level names are exactly the sort of thing the other sixty checkouts
shadow.

MONOLOGUE, NOT DIALOGUE. Upstream's headline use is multi-speaker podcasts, but
`example/infer_tts.sh` is the single-speaker path and that is what this does: one
speaker `S1`, one turn. `process_single_input` parses the speaker out of a
`[S1]`-prefixed string with a regex that has no fallback, so the tag is not
decoration — text without it raises `AttributeError` on `match.group`.

CLONING IS MANDATORY AND SO IS THE TRANSCRIPT. There is no preset-voice mode:
`prompt_audio` and `prompt_text` are both required arguments of `cli/tts.py`,
and the LLM is conditioned on the prompt transcript's tokens alongside the
prompt's speech tokens. Handing it an empty transcript leaves the two streams
misaligned, which is the failure that made LLaSA come back silent. So the
catalog row carries `needs_ref_text` and this recipe declines a clip whose
`.txt` sidecar is missing rather than degrading quietly.

DIALECTS ARE A DIFFERENT CHECKPOINT. `<|Sichuan|>`, `<|Henan|>` and `<|Yue|>`
prefixes only work on `SoulX-Podcast-1.7B-dialect`, and `podcast_format_parser`
asserts on the prefix rather than ignoring it. Nothing here emits one: the
catalog gives these rows `en` and `zh`, and Mandarin on the base model is the
supported path.

WHY `torch.cuda` IS NEVER MENTIONED BELOW. `soulxpodcast/models/soulxpodcast.py`
calls `.cuda()` unqualified in nine places and `engine/llm_engine.py` hardcodes
the string `"cuda:0"`. Those disagree the moment a process can see more than one
card — but `axory.runners.pool` starts every worker with `CUDA_VISIBLE_DEVICES`
already narrowed to its own GPU, so inside a worker there is only ever a device
0 and the two spellings mean the same card. This recipe therefore does not try
to honour the `device` argument beyond the CPU/GPU distinction, and it must not:
setting a device index here would make the flow decoder and the LLM disagree.

PINS. `transformers==4.57.1` is the version upstream pins and the one the custom
Qwen3 wiring in `llm_engine.py` was written against; it cannot go in the shared
venv, which is on 5.x for vLLM. `torch`/`torchaudio` are deliberately left
unpinned against upstream's `2.7.1` — that build has no sm_120 kernels and will
not run on this host's Blackwell cards; `tts_env.repair_torch_for_host` sorts
out the right one after install. `gradio` is in `requirements.txt` for `webui.py`
and is left out.

The vLLM engine (`llm_engine="vllm"`) exists upstream and is the obvious
accelerator for a 1.7B autoregressive LLM. It is off here because `initiate_model`
silently falls back to the HF engine when vLLM is absent, so a broken vLLM install
would look like a merely slow model rather than a failure — and because vLLM in an
isolated venv pins its own torch, which is the fight this recipe already avoids.
Worth revisiting once the throughput ladder says where the time actually goes.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "einops",
    "onnxruntime-gpu",
    "s3tokenizer",
    "diffusers",
    "tqdm",
    # See "PINS": upstream's exact versions for the two that matter.
    "transformers==4.57.1",
    "accelerate==1.10.1",
]

ISOLATED_ENV = True

# Upstream builds on 3.11; 3.12 is the isolated default and nothing here needs
# a 3.11-only API, but the checkout is only ever tested against those two.
PYTHON_VERSION = "3.12"

# `soulxpodcast` is imported by bare top-level name from the checkout root, and
# so are `cli` and `api`. Naming the one checkout keeps the other ~60 — three of
# which own a top-level `utils`, `models` or `tools` — off this worker's path.
SOURCE_CLONES = ["SoulX-Podcast"]


import os
import sys

# Fixed by the HiFT vocoder; `cli/tts.py` writes its output at this rate and the
# config carries no other number to read it off.
_SAMPLE_RATE = 24000

# What upstream's own example passes. RAS (repetition-aware sampling) is the
# thing that stops the AR head looping on a long turn.
_RAS_WINDOW = 25
_RAS_TAU = 0.2

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    def __init__(self, model, dataset, sample_rate):
        self.model = model
        self.dataset = dataset
        self.sample_rate = sample_rate


def _clone_root() -> str:
    """The SoulX-Podcast checkout, in front of everything else on the path.

    `source_clone_dirs()` appends the clones alphabetically, which is fine right
    up until another checkout owns a name this one imports. Removing before
    inserting rather than skipping when already present is the lesson GPT-SoVITS
    taught: being *on* the path is not the same as being ahead of the checkouts
    that shadow you.
    """
    for entry in list(sys.path):
        candidate = os.path.join(entry, "soulxpodcast")
        if os.path.isdir(candidate):
            while entry in sys.path:
                sys.path.remove(entry)
            sys.path.insert(0, entry)
            return entry
    raise RuntimeError(
        "the SoulX-Podcast checkout is not on sys.path; `SOURCE_CLONES` should "
        "have put .cache/git_src/SoulX-Podcast there"
    )


def _restore_torchaudio_load() -> None:
    """Give `torchaudio.load` back to soundfile.

    `utils/dataloader.py` calls `torchaudio.load(prompt_wav, backend='soundfile')`.
    torchaudio 2.9 retired its own decoders and forwards `load` to TorchCodec —
    *including* when the caller names a backend — so that line raises
    `ImportError: TorchCodec is required` in a fresh isolated env. `tts_env_worker`
    installs the same shim for every isolated recipe, so in the pool this is a
    no-op; it stays for the bare probe, which is when a missing decoder is most
    confusing. Installing `torchcodec` instead would link compiled ops against
    one exact torch build, and `repair_torch_for_host` replaces torch afterwards.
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
            data = handle.read(frames=frames,
                               dtype="float32" if normalize else "int32",
                               always_2d=True)
        tensor = torch.from_numpy(data)
        return (tensor.T.contiguous() if channels_first else tensor), rate

    _load.__axory_shim__ = True
    torchaudio.load = _load


def _snapshot(hf_model_id: str) -> str:
    """A local directory for the checkpoint.

    `Config(model=...)` is a *directory*: `dataloader.py` opens
    `{model}/campplus.onnx` by string concatenation and `initiate_model` reads
    `{model}/soulxpodcast_config.json` the same way, so a Hub id would produce a
    `FileNotFoundError` naming a path that looks like a repo.
    """
    if os.path.isdir(hf_model_id):
        return os.path.abspath(hf_model_id)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=hf_model_id,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
        # The repo carries the technical report, a logo and three WeChat QR
        # codes. None of it is needed and the PDF alone is several megabytes.
        ignore_patterns=["assets/*"],
    )


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs in CPU convolutions of 128 channels or more; the flow
    # decoder and the HiFT vocoder are both that shape.
    torch.backends.mkldnn.enabled = False
    _clone_root()
    _restore_torchaudio_load()

    from soulxpodcast.utils.infer_utils import initiate_model

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "SoulX-Podcast hardcodes `.cuda()` in its flow decoder, vocoder and "
            "speech tokenizer; there is no CPU path to fall back to"
        )

    model, dataset = initiate_model(
        # `set_all_random_seed` is called with this inside `initiate_model`. A
        # fixed value keeps a re-run of the same clip reproducible; the corpus
        # gets its variety from the text and the reference speaker, not from
        # sampling noise we cannot trace.
        seed=1988,
        model_path=_snapshot(hf_model_id),
        # See the docstring: the vLLM engine is deliberately not selected.
        llm_engine="hf",
        # fp32 flow. fp16 is upstream's speed flag and it changes the decoder's
        # output; if the ladder wants it, measure the rejection rate first.
        fp16_flow=False,
    )
    return _Runtime(model, dataset, _SAMPLE_RATE)


def _reference(voice_id: str):
    """(clip path, transcript). Raises rather than cloning badly.

    Both halves are required — see "CLONING IS MANDATORY AND SO IS THE
    TRANSCRIPT". Kept free of any `axory` import: recipes run in isolated
    virtualenvs where only `PIP_PACKAGES` exists.
    """
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        raise RuntimeError(
            "SoulX-Podcast has no preset voices; voice_id must be a reference clip"
        )
    if not os.path.isfile(candidate):
        raise RuntimeError(f"reference clip {candidate!r} is not a readable file")
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"no transcript beside {candidate}: SoulX-Podcast conditions the LLM "
            "on the prompt's text tokens and mis-aligns without them"
        )
    with open(sidecar, encoding="utf-8") as handle:
        transcript = handle.read().strip()
    if not transcript:
        raise RuntimeError(f"the transcript beside {candidate} is empty")
    return candidate, transcript


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    # No language argument exists. The model reads the script and the dialect
    # tags belong to a checkpoint this recipe does not load; keeping these rows
    # to en/zh is the catalog's job.
    del language

    reference, transcript = _reference(voice_id)

    from soulxpodcast.config import SamplingParams
    from soulxpodcast.utils.infer_utils import process_single_input

    data = process_single_input(
        runtime.dataset,
        # See "MONOLOGUE, NOT DIALOGUE": the `[S1]` tag is parsed, not cosmetic.
        [f"[S1]{text.strip()}"],
        [reference],
        [transcript],
        False,
        [""],
    )
    # `process_single_input` builds its own `SamplingParams` with the same three
    # values; this is here so the import above is not dead weight and so the
    # settings are visible at the call site rather than three files away.
    data["sampling_params"] = SamplingParams(
        use_ras=True, win_size=_RAS_WINDOW, tau_r=_RAS_TAU
    )

    with torch.inference_mode():
        result = runtime.model.forward_longform(**data)

    wavs = result.get("generated_wavs") or []
    if not wavs:
        raise RuntimeError("SoulX-Podcast returned no audio")
    # One turn in, one turn out — but concatenated rather than indexed, because
    # `forward_longform` is free to split a long turn and taking `[0]` would
    # silently truncate it.
    samples = torch.cat(wavs, dim=1).squeeze(0).float().cpu().numpy()
    if samples.size == 0:
        raise RuntimeError("SoulX-Podcast produced an empty waveform")
    sf.write(out_wav, samples, runtime.sample_rate)
    return runtime.sample_rate
