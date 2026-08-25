"""dots.tts — one recipe for the `-base` and `-soar` checkpoints.

149.9 hours of the run sit on these two catalog rows and every automated tier
lost both, because there is nothing for them to find: the repos carry a
`config.json` in the project's own schema, no `model_type`, and no
`auto_map`, so `Auto*` has nothing to dispatch on and `transformers.pipeline`
never gets a look in. The reader for that schema is the project's own
`DotsTtsModel.from_pretrained`, which arrives with `pip install dots.tts`.

The two checkpoints are the same architecture with the same entry point — a
pretrained base and a SOAR-aligned refinement of it — so one file serves both,
and `ALIASES` points the second slug here rather than duplicating a hundred
lines. `load()` is handed the Hub id to fetch, so nothing here has to know which
of the two it is running.

WHAT IS NOT GUESSABLE FROM THE CARD:

*   Output is **48 kHz**, higher than anything else in this catalog, and it is
    read off `model.config.vocoder.sample_rate` rather than written down here
    because the fixed-step distilled siblings (`-mf`, `-mf-1step`) share this
    code path and could differ.

*   `num_steps` and `guidance_scale` are left as `None` on purpose. The
    MeanFlow artifacts lock their sampling contract in the config and
    `resolve_sampling_options` *rejects* an override of a locked contract, so
    passing the base checkpoint's documented `10`/`1.2` would be correct here
    and a hard failure on a sibling. `None` means "use whatever the artifact
    says", which is right for all of them.

*   Cloning has two modes and the reference text decides which. With a
    transcript it is continuation cloning — the documented best-similarity path;
    without one it falls back to the speaker x-vector alone. Both are real modes
    upstream, so unlike Dia a clip with no `.txt` sidecar is still usable and the
    catalog row does not need `needs_ref_text`. Handing the model a transcript
    that does not match the audio would be worse than handing it none, which is
    why the sidecar is required to be non-empty rather than merely present.

*   `_check_torch_env` raises outright for `bfloat16` without CUDA, so precision
    is chosen from the device instead of being hardcoded.

*   `DotsTtsRuntime.__init__` does `torch.device("cuda")` with no index and
    ignores the device string it was never given. That resolves to the *current*
    device, so `torch.cuda.set_device` is what actually pins this runtime to the
    GPU the pool assigned it; without it every instance would pile onto cuda:0
    and the second GPU would sit idle.

*   `optimize=True` is `torch.compile` with a warmup at load. It is off here.
    The pool spawns and re-spawns instances and measures RTF over a handful of
    clips at a time, so a one-time multi-minute compile is charged against
    throughput far more often than it is amortised. Turn it on only if these
    rows ever get a long-lived single-process runner.

WHY `pip install dots.tts` AND NOT THE CHECKOUT. `.cache/git_src/dots.tts`
exists and is a `src/` layout, so the clone root alone puts nothing importable
on the path; and the checkout tracks main while the checkpoints are released
against a version. The PyPI package is the released one. It drags `gradio` in
as a hard dependency for a web demo no worker will ever start — about 300 MB of
env for nothing — but the alternative is hand-listing a dependency set that
upstream is free to change under us, and getting that wrong fails at import in
a worker rather than at install time here.

`WeTextProcessing` is not optional either, however unused: `dots_tts/utils/text.py`
imports `tn.chinese.normalizer` and `tn.english.normalizer` at module scope, so
the pynini stack has to be installed even though `normalize_text` stays off.
"""
# `dots.tts` pulls its own pinned world: torch>=2.8, transformers>=4.57,<5 in
# practice, pydantic>=2.12, numpy>=2.2. The shared venv is on transformers 5.x
# for vLLM and will not be downgraded, so this cannot run there.
PIP_PACKAGES = ["dots.tts", "soundfile", "numpy"]

ISOLATED_ENV = True

# `requires-python = ">=3.10,<3.13"`. The isolated-venv default is already 3.12,
# but the pin is written down so a future default of 3.13 fails here loudly
# rather than at `pip install`.
PYTHON_VERSION = "3.12"

# Nothing is imported from a checkout; the package comes from PyPI. Declared
# empty so `source_clone_dirs()` does not hand this worker all ~60 clones, three
# of which own a top-level `utils`, `models` or `tools` that would shadow the
# installed package's own.
SOURCE_CLONES = []


import os
import sys

# The recipe protocol's "the caller did not say" values.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


def _import_runtime() -> type:
    """`DotsTtsRuntime`, past the package's obsolete torch/torchaudio guard.

    `dots_tts/__init__.py` is fifty-seven lines and all of it is one check:
    it reads the two distributions' versions out of `importlib.metadata` and
    raises unless their *minor* numbers match. That was true when torch and
    torchaudio were released in lockstep and stopped being true when the two
    version lines diverged — this host runs torch 2.13.0 with torchaudio
    2.11.0, which is the correct pairing and which the guard rejects outright.
    Resolve pass 8 lost both dots.tts rows to it, after a clean install, with a
    message telling us to downgrade to torch 2.8: a build with no sm_120 kernels
    that could not run on this machine at all.

    Nothing can be pinned around it and there is no opt-out env var, so the
    package is assembled by hand: a synthetic parent registered under the real
    name with the real `__path__`, then the submodule imported normally
    underneath it. `__init__.py` never executes, and since the check is the
    entire file, nothing is lost by that.

    The real import is attempted first. If a future host does have matching
    version lines — or upstream drops the check — this costs one import and
    takes the ordinary path.

    Not a filesystem repair: editing `__init__.py` in site-packages would be
    undone by the next `pip install` in this env, and invisible when it was not.
    """
    try:
        from dots_tts.runtime import DotsTtsRuntime

        return DotsTtsRuntime
    except RuntimeError as exc:
        if "minor versions do not match" not in str(exc):
            raise

    import importlib
    import importlib.util
    import types

    # The failed import leaves a half-built parent behind; it has to go, or the
    # machinery below finds it and skips straight back to the broken one.
    for name in list(sys.modules):
        if name == "dots_tts" or name.startswith("dots_tts."):
            del sys.modules[name]

    spec = importlib.util.find_spec("dots_tts")
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    if not locations:
        raise RuntimeError("dots_tts is installed but has no package directory")

    package = types.ModuleType("dots_tts")
    package.__path__ = locations
    # Registered before the submodule executes, because every `from dots_tts.x
    # import y` inside the package makes the import machinery look the parent up.
    sys.modules["dots_tts"] = package
    try:
        runtime = importlib.import_module("dots_tts.runtime")
    except Exception:
        sys.modules.pop("dots_tts", None)
        raise
    return runtime.DotsTtsRuntime


class _Runtime:
    def __init__(self, runtime, sample_rate):
        self.runtime = runtime
        self.sample_rate = sample_rate


def load(hf_model_id: str, device: str):
    import torch

    # This host SIGFPEs in CPU convolutions of 128 channels or more, and the
    # 48 kHz vocoder is exactly that shape. Harmless on the GPU path; the point
    # is the CPU fallback and the bare probe.
    torch.backends.mkldnn.enabled = False

    on_gpu = str(device).startswith("cuda")
    if on_gpu and torch.cuda.is_available():
        # See the docstring: the runtime pins itself to the *current* device.
        index = 0
        if ":" in str(device):
            index = int(str(device).split(":", 1)[1])
        torch.cuda.set_device(index)

    runtime_class = _import_runtime()

    runtime = runtime_class.from_pretrained(
        hf_model_id,
        precision="bfloat16" if on_gpu else "float32",
        optimize=False,
    )
    return _Runtime(runtime, int(runtime.sample_rate))


def _reference(voice_id: str):
    """(clip path, transcript or None), or (None, None) when this is not a clone.

    A path with no readable, non-empty `.txt` sidecar still clones — see the
    docstring — it just clones from the x-vector rather than by continuation.
    Deliberately free of any `axory` import: recipes run in isolated virtualenvs
    where only `PIP_PACKAGES` exists.
    """
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None, None
    if not os.path.isfile(candidate):
        return None, None
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    transcript = None
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, encoding="utf-8") as handle:
                transcript = handle.read().strip() or None
        except OSError:
            transcript = None
    return candidate, transcript


def _language_tag(language: str):
    """An explicit language tag, or None to let the model infer one.

    `_resolve_language` *raises* on anything `langcodes` cannot resolve, and the
    protocol's own placeholder — the literal string `"Auto"` — is one of those
    things. Mapping the placeholders to `None` here keeps the probe from failing
    on its own default. Every ISO code the catalog uses resolves fine.
    """
    candidate = (language or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None
    return candidate


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    reference, transcript = _reference(voice_id)

    with torch.inference_mode():
        result = runtime.runtime.generate(
            text=text,
            prompt_audio_path=reference,
            prompt_text=transcript,
            language=_language_tag(language),
            # See the docstring: `None` means "whatever this artifact locked in",
            # which is the only value correct for every checkpoint in the family.
            num_steps=None,
            guidance_scale=None,
            # Off: it is the pynini-backed WeTextProcessing pass, and the corpus
            # text has already been normalised upstream.
            normalize_text=False,
        )

    audio = result["audio"]
    samples = audio.detach().float().cpu().squeeze().numpy()
    if samples.size == 0:
        raise RuntimeError("dots.tts produced an empty waveform")
    rate = int(result.get("sample_rate") or runtime.sample_rate)
    sf.write(out_wav, samples, rate)
    return rate
