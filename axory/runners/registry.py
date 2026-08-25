"""Choose a backend implementation for a model, from its catalog entry.

The workbook names three inference frameworks — SGLang, vLLM, and "none" — and
the catalog records a finer-grained `engine` per model (fish, moshi, cosyvoice,
piper, and so on). Those engine names describe the *upstream project*, not a
distinct integration we hand-write: almost all of them are ordinary Hub repos
that the legacy solver already knows how to load.

So the mapping is short on purpose. vLLM and SGLang get real adapters because
those genuinely change how inference runs (continuous batching, a server
process, paged attention) and the sheet's throughput numbers assume them.
Everything else routes to the solver, which tries the cheap paths first and only
escalates to isolated environments and generated recipes when it must.

Adding a hand-written adapter later is a one-line change here, and worth doing
for any model where the generic path proves slow or unreliable — but starting
with forty stubs that all wrap the same fallback would be forty places to fix
the same bug.

Global variables:
    ENGINE_BACKENDS: engine name -> factory.
"""
from __future__ import annotations

from typing import Any, Callable

from axory.logging_setup import get_logger
from axory.runners.base import Backend

log = get_logger("axory.runners.registry")

# Frameworks from the allocation sheet. The trailing `*` in the workbook marks a
# low/medium-confidence recommendation, which we treat as "try it, fall back".
FRAMEWORK_VLLM = "vllm"
FRAMEWORK_SGLANG = "sglang"
FRAMEWORK_NONE = "none"


def normalise_framework(value: str) -> str:
    text = (value or "").strip().lower().rstrip("*").strip()
    if text.startswith("vllm"):
        return FRAMEWORK_VLLM
    if text.startswith("sglang"):
        return FRAMEWORK_SGLANG
    return FRAMEWORK_NONE


def _solver_backend(spec: dict) -> Backend:
    from axory.runners.solver import SolverBackend

    return SolverBackend(
        name=spec["name"],
        repo_id=spec["repo_id"],
        device=spec.get("device", "cuda:0"),
        voice_id=spec.get("voice_id", "default"),
        language_hint=spec.get("language_hint", "Auto"),
        supports_cloning=bool(spec.get("supports_cloning", False)),
        needs_ref_text=bool(spec.get("needs_ref_text", False)),
    )


def _vllm_backend(spec: dict) -> Backend:
    from axory.runners.accelerated import VLLMBackend

    return VLLMBackend(spec)


def _sglang_backend(spec: dict) -> Backend:
    from axory.runners.accelerated import SGLangBackend

    return SGLangBackend(spec)


def _selftest_backend(spec: dict) -> Backend:
    from axory.runners.selftest import SineBackend

    return SineBackend(spec)


ENGINE_BACKENDS: dict[str, Callable[[dict], Backend]] = {
    FRAMEWORK_VLLM: _vllm_backend,
    FRAMEWORK_SGLANG: _sglang_backend,
    FRAMEWORK_NONE: _solver_backend,
    "solver": _solver_backend,
    "selftest": _selftest_backend,
}


def build_backend(spec: dict) -> Backend:
    """Instantiate the backend a spec asks for, falling back to the solver.

    Called inside the worker process, so an unknown or broken accelerated
    backend degrades to the generic path instead of killing the instance — a
    model that runs slowly still produces data, one that does not run produces
    none.
    """
    # An explicit `engine` overrides the sheet's framework column; the run's
    # self-test uses it to exercise this whole path without a real model.
    explicit = (spec.get("engine") or "").strip().lower()
    framework = explicit if explicit in ENGINE_BACKENDS else normalise_framework(
        spec.get("framework", "")
    )
    if spec.get("force_solver"):
        framework = FRAMEWORK_NONE
    factory = ENGINE_BACKENDS.get(framework, _solver_backend)
    try:
        return factory(spec)
    except Exception as exc:
        if factory is _solver_backend:
            raise
        log.warning(
            "%s backend unavailable for %s (%s); falling back to the generic solver",
            framework, spec.get("name"), exc,
        )
        return _solver_backend(spec)


def make_spec(
    *,
    name: str,
    repo_id: str,
    framework: str,
    staging_dir: str,
    device: str = "cuda:0",
    supports_cloning: bool = False,
    needs_ref_text: bool = False,
    voice_id: str = "default",
    language_hint: str = "Auto",
    engine: str = "",
    extra: Any = None,
) -> dict:
    """Build the JSON-safe spec the worker process receives.

    `engine` overrides the sheet's framework column and is only set by tests and
    the self-check, which need a backend that is not a real model.
    """
    spec = {
        "name": name,
        "repo_id": repo_id,
        "framework": framework,
        "staging_dir": staging_dir,
        "device": device,
        "supports_cloning": supports_cloning,
        # Only consulted when choosing a reference clip, never by a backend: a
        # recipe learns the prompt text from the `.txt` sidecar beside the clip,
        # which is what lets the flag cross into an isolated venv without
        # widening the `synthesize` signature every recipe implements.
        "needs_ref_text": needs_ref_text,
        "voice_id": voice_id,
        "language_hint": language_hint,
    }
    if engine:
        spec["engine"] = engine
    if extra:
        spec["extra"] = extra
    return spec
