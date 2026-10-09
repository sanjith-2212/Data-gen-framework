"""Fully automatic HF TTS resolution — no per-model hand adapters.

For any Hub TTS id the pipeline:
  1. Reuse a cached recipe under .cache/tts_recipes/ (if it still probes OK)
  2. Try transformers.pipeline('text-to-speech')
  3. Try generic AutoProcessor + AutoModel (+ chat template / save_audio)
  4. Ask SCRIPT_LLM to write a recipe from Hub README + prior errors,
     install PIP_PACKAGES, then *execute a real probe synth* and retry on failure
  5. Re-run those recipes inside a dedicated uv venv (own Python version and
     dependency set) when the shared environment can't satisfy them
  6. Cache the winning recipe for next runs

Dependencies that can never work here (CUDA/C++-only builds on Windows) abort
the retry loop immediately rather than consuming the whole LLM budget.

Gated / unauthorized Hub repos also abort immediately: a 403 cannot be fixed by
pip installs, LLM recipes, or an isolated venv.

Classes:
    UnsupportedPlatformError: Raised when a model needs something this machine
        fundamentally cannot provide. Callers treat it as final and stop
        retrying, instead of mistaking it for a transient failure.
    HubAccessError: Raised when the Hub refuses downloads (gated repo, missing
        or unauthorized HF_TOKEN). Same fail-fast contract as above.

Global variables:
    Session caches (all keyed by Hub model id unless noted, all reset per
    process — the recipe files under .cache/ are what survive restarts):
      _LOCK: Guards the caches below against concurrent resolves.
      _SOLVE_FAIL: model id -> failure message, so a model that already failed
          fails fast for the rest of the run.
      _RESOLVED: model id -> resolved backend dict, so a model loads once.
      _PIP_ATTEMPTED: Package specs already passed to pip this session.
      _GIT_HINTS: Module root (or '*') -> GitHub URLs to try when a PyPI name
          turns out to be a stub that doesn't provide the module.
      _LAST_RECIPE_SOURCES: model id -> recipe sources the LLM produced
          in-process, so the isolated-env tier can retry them before spending
          another LLM call.

    Package knowledge:
      _PIP_SKIP_TOKENS: Tokens scraped from READMEs that aren't installable.
      _MODULE_TO_PIP: Import root -> PyPI distribution, where they differ.
      _PIP_ALIASES: Names models ask for that aren't distributions at all
          (`espeak-ng`, `sklearn`); one of these left unmapped fails the whole
          install transaction and takes the valid packages down with it.
      _NO_WINDOWS_WHEEL: Import root -> why it can't work on Windows. These
          compile CUDA/C++ from source and publish no Windows wheels.
      _BUILD_FAILURE_MARKERS: Substrings identifying a native build failure.

    Error parsing:
      _INSTALL_HINT_RE: Finds "pip install X" / "X is required" in an error
          message, for libraries that signal a missing optional dependency in
          prose rather than by raising ModuleNotFoundError.
      _HINT_STOPWORDS: Words that match _INSTALL_HINT_RE but aren't packages.

    Prompting:
      RECIPE_SYSTEM: System prompt telling the LLM what shape a recipe module
          must have (PIP_PACKAGES, optional PYTHON_VERSION, load, synthesize).

Env:
  AUTO_INSTALL_TTS_DEPS=1
  AUTO_TTS_LLM_SOLVE=1
  AUTO_TTS_LLM_RETRIES=4
  AUTO_TTS_ISOLATED_ENV=1
  TTS_RECIPE_DIR=...
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from urllib.parse import quote

_LOCK = threading.Lock()
_SOLVE_FAIL: dict[str, str] = {}
_RESOLVED: dict[str, dict[str, Any]] = {}  # model_id -> {synthesize, meta}
# Bounds how many models can be simultaneously "warm" (weights loaded / an
# isolated-env subprocess kept alive) in this worker process. Per-source cache
# purging only fires once a source's *entire* job queue in the run is done —
# if job claiming interleaves between several different sources before any one
# of them finishes, every touched model stays resident at once with nothing
# capping it, which is how five different models' isolated subprocesses ended
# up alive simultaneously and exhausted the GPU. Small and conservative on
# purpose: this is a safety bound, not a performance knob.
MAX_WARM_TTS_BACKENDS = int(os.getenv("MAX_WARM_TTS_BACKENDS", "2"))
_PIP_ATTEMPTED: set[str] = set()  # avoid re-running identical installs this session
_GIT_HINTS: dict[str, list[str]] = {}  # module root (or '*') -> candidate git URLs
_LAST_RECIPE_SOURCES: dict[str, list[str]] = {}  # carried from in-process to isolated


def recipe_dir() -> Path:
    root = os.getenv("TTS_RECIPE_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), ".cache", "tts_recipes"
    )
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(hf_model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", hf_model_id.strip())[:120]


def normalize_hf_repo_id(hf_model_id: str) -> str:
    """Hub ids always use forward slashes — never OS path separators."""
    return (hf_model_id or "").strip().replace("\\", "/")


def materialize_for_load(hf_model_id: str) -> str:
    """Return a from_pretrained path that is safe on this OS.

    Several Hub `trust_remote_code` processors do `Path(repo_id)` before calling
    AutoConfig. On Windows that turns ``org/model`` into ``org\\model``, which
    huggingface_hub then rejects as an invalid repo id. Loading from a local
    snapshot path avoids the bug entirely.
    """
    mid = normalize_hf_repo_id(hf_model_id)
    if not mid:
        return mid
    if os.path.isdir(mid):
        return os.path.abspath(mid)
    if os.name != "nt":
        return mid
    from huggingface_hub import snapshot_download

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    print(f"  [hf_tts] snapshotting {mid} locally (Windows Path/repo-id workaround)")
    try:
        return snapshot_download(repo_id=mid, token=token)
    except Exception as exc:
        raise_if_hub_access_error(exc, mid)
        raise


def recipe_path(hf_model_id: str) -> Path:
    return recipe_dir() / f"{_slug(hf_model_id)}.py"


def meta_path(hf_model_id: str) -> Path:
    return recipe_dir() / f"{_slug(hf_model_id)}.meta.json"


def auto_install_enabled() -> bool:
    return os.getenv("AUTO_INSTALL_TTS_DEPS", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def llm_solve_enabled() -> bool:
    return os.getenv("AUTO_TTS_LLM_SOLVE", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def isolated_env_enabled() -> bool:
    return os.getenv("AUTO_TTS_ISOLATED_ENV", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def llm_retries() -> int:
    try:
        return max(1, int(os.getenv("AUTO_TTS_LLM_RETRIES", "4")))
    except ValueError:
        return 4


def clear_solve_fail(hf_model_id: Optional[str] = None) -> None:
    with _LOCK:
        if hf_model_id is None:
            _SOLVE_FAIL.clear()
            _RESOLVED.clear()
        else:
            _SOLVE_FAIL.pop(hf_model_id, None)
            _RESOLVED.pop(hf_model_id, None)


def _close_runtime(resolved: Optional[dict]) -> None:
    """Best-effort terminate an isolated-env subprocess (RecipeWorker.close());
    a no-op for in-process runtimes that don't define close(). Popping a dict
    entry alone does not do this — the subprocess (and its GPU memory) stays
    alive until Python happens to garbage-collect the object, which can be
    delayed indefinitely."""
    if not isinstance(resolved, dict):
        return
    close = getattr(resolved.get("runtime"), "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def drop_resolved_backend(hf_model_id: str) -> None:
    """Drop in-process backend cache so a purged model can be re-wired."""
    with _LOCK:
        _close_runtime(_RESOLVED.pop(hf_model_id, None))


def currently_warm_pids() -> set:
    """PIDs of every isolated-env RecipeWorker this process currently has
    legitimately cached in _RESOLVED (up to MAX_WARM_TTS_BACKENDS of them).

    Callers passing tts_env.reap_orphaned_recipe_workers a protected_pids set
    MUST source it from here — see that function's docstring for why a blind
    sweep of every tracked PID would otherwise also kill a sibling model's
    still-wanted warm backend, not just genuine leftovers.
    """
    with _LOCK:
        pids = set()
        for resolved in _RESOLVED.values():
            proc = getattr(resolved.get("runtime"), "proc", None)
            pid = getattr(proc, "pid", None)
            if pid is not None:
                pids.add(pid)
        return pids


def _reap_after_eviction() -> None:
    """Best-effort sweep right after popping an entry out of _RESOLVED.

    _close_runtime()'s call to RecipeWorker.close() can fail to CONFIRM the
    subprocess actually died (e.g. slow CUDA/driver teardown) — when that
    happens, close() deliberately leaves the PID tracked in tts_env's
    _ACTIVE_PIDS rather than losing track of it (see close()'s docstring), but
    nothing then re-checks it until some OTHER job elsewhere happens to fail
    and trigger worker.py's failure-handler reap. Observed live: a worker
    briefly had 3 isolated-env subprocesses alive at once (cap is 2) because
    the just-evicted one from a few minutes earlier still hadn't been swept.
    Safe to call unconditionally here (unlike a blanket periodic sweep would
    be): currently_warm_pids() is read AFTER the pop above, so it correctly
    protects every model still legitimately cached, and only ever targets the
    one we just evicted (or any other true leftover) — never something still
    wanted. Must be called with _LOCK already released (currently_warm_pids()
    re-acquires it, and _LOCK is a plain non-reentrant Lock).
    """
    try:
        from tts_env import reap_orphaned_recipe_workers

        protected = currently_warm_pids()
        reaped = reap_orphaned_recipe_workers(protected_pids=protected)
        if reaped:
            print(f"  [hf_tts] _reap_after_eviction: reaped {reaped} leftover(s), protected={sorted(protected)}")
    except Exception as exc:
        # Previously a bare `except Exception: pass` -- a live incident showed
        # 3 isolated-env subprocesses alive at once on a worker (cap is 2)
        # with no error anywhere to explain why the eviction sweep didn't
        # clean up the oldest one. Silent failure here defeats the whole
        # point of this safety net; at minimum it must be visible in the log.
        print(f"  [hf_tts] _reap_after_eviction failed: {type(exc).__name__}: {exc}")


def _evict_oldest_resolved() -> None:
    """Must be called with _LOCK held. See MAX_WARM_TTS_BACKENDS docstring.

    Deliberately does NOT reap here: at this point the NEW entry that
    triggered this eviction hasn't been inserted into _RESOLVED yet (see
    _cache_resolved below), so currently_warm_pids() would not protect it —
    an early version of this fix reaped right here and briefly killed the
    brand-new entry it was making room for, before _cache_resolved got a
    chance to register it. _cache_resolved does the reap itself, strictly
    after inserting the new entry.
    """
    while len(_RESOLVED) >= MAX_WARM_TTS_BACKENDS:
        oldest_id = next(iter(_RESOLVED))
        _close_runtime(_RESOLVED.pop(oldest_id))


def evict_oldest_warm_backend_if_full() -> Optional[str]:
    """If this worker's warm-backend cache is already at MAX_WARM_TTS_BACKENDS,
    evict the single oldest entry. Returns the evicted model id, or None if
    the cache wasn't full (nothing evicted).

    _evict_oldest_resolved (above) only ever runs from _cache_resolved, which
    only fires when a NEW model's resolve attempt actually SUCCEEDS — but if
    the cache is already full of large models, a genuinely different model
    can never succeed in the first place (no GPU room left), so it can never
    reach _cache_resolved, so the stale entries never get a chance to evict.
    Observed live: two large models stayed cached and warm on one worker while
    every other model its queue asked for kept failing with the same CUDA OOM
    for 40+ minutes straight, zero successes in between — a real deadlock, not
    just inefficient contention. worker.py's failure handler calls this
    specifically when the failure looks like GPU-memory exhaustion (see
    MEMORY_PRESSURE_MARKERS) for a model that ISN'T itself already cached,
    freeing a slot so that model's next job-level retry (mark_job_failed's
    existing pending -> reclaim -> retry cycle) has a real chance instead of
    repeating the exact same doomed attempt against the same stuck cache.
    """
    with _LOCK:
        if len(_RESOLVED) < MAX_WARM_TTS_BACKENDS:
            return None
        oldest_id = next(iter(_RESOLVED))
        _close_runtime(_RESOLVED.pop(oldest_id))
    _reap_after_eviction()
    return oldest_id


def _stamp_architecture_family_from_resolve(hf_model_id: str, hub_ctx: dict) -> None:
    """Resolve-time refinement of architecture_family, best-effort.

    discover_models.classify_architecture_family's substring table is the
    primary signal and runs at discovery time, before a model has ever been
    resolved. This fills the gap for genuinely novel models that table misses
    -- hub_ctx['config_model_type'] is the real HF config.json `model_type`,
    already fetched by fetch_hub_context() and otherwise discarded after use.
    only_if_unset=True (registry default) means this never overwrites a
    discovery-time classifier hit with a possibly-noisier raw config value.
    Never raises: a classification miss here must not fail a resolve that
    otherwise succeeded.
    """
    model_type = hub_ctx.get("config_model_type")
    if not model_type:
        return
    try:
        import registry as reg
        from discover_models import resolve_source_ref

        source_id = resolve_source_ref(hf_model_id)
        if source_id:
            reg.set_source_architecture_family(source_id, model_type)
    except Exception as exc:
        print(f"  [hf_tts] architecture_family stamp skipped for {hf_model_id!r}: {exc}")


def _cache_resolved(hf_model_id: str, resolved: dict) -> None:
    """Must be called with _LOCK held."""
    is_new = hf_model_id not in _RESOLVED
    will_evict = is_new and len(_RESOLVED) >= MAX_WARM_TTS_BACKENDS
    # Verbose, unconditional by default (not just on reap) -- a prior
    # diagnostic only logged when reap_orphaned_recipe_workers actually
    # reaped something, and a live incident showed 3 isolated-env subprocesses
    # alive per worker (cap is 2) with NOTHING printed at all, meaning either
    # this function never even attempted eviction (will_evict False when it
    # should have been True) or eviction ran but reaped 0 for some other
    # reason -- this print settles which, on every single call. That incident
    # was never confirmed fixed, so this stays on by default rather than
    # being ripped out blind; set HF_TTS_VERBOSE_CACHE=0 once it's been
    # confirmed resolved to quiet it back down.
    if os.getenv("HF_TTS_VERBOSE_CACHE", "1").strip() not in ("0", "false", "no"):
        print(
            f"  [hf_tts] _cache_resolved({hf_model_id!r}): is_new={is_new} "
            f"will_evict={will_evict} _RESOLVED keys before={list(_RESOLVED.keys())}"
        )
    if is_new:
        _evict_oldest_resolved()
    _RESOLVED[hf_model_id] = resolved
    if will_evict:
        # Reap strictly AFTER inserting the new entry above, so
        # currently_warm_pids() protects it too — reaping any earlier (e.g.
        # from inside _evict_oldest_resolved itself) would see this model's
        # own brand-new PID as "not yet in _RESOLVED" and wrongly kill it.
        _LOCK.release()
        try:
            _reap_after_eviction()
        finally:
            _LOCK.acquire()


def _github_token() -> str:
    return (os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or "").strip()


def _github_auth_url(url: str) -> str:
    token = _github_token()
    if not token:
        return url
    raw = (url or "").strip()
    prefix = "https://github.com/"
    if not raw.startswith(prefix):
        return raw
    if "@" in raw.split("/", 3)[2]:
        return raw
    return f"https://x-access-token:{quote(token, safe='')}@github.com/{raw[len(prefix):]}"


def _pip_install_spec(spec: str) -> str:
    tok = (spec or "").strip()
    if tok.startswith("git+https://github.com/"):
        return "git+" + _github_auth_url(tok[4:])
    return tok


def _pip_call_env() -> dict:
    env = os.environ.copy()
    # Never block for terminal credential prompts during unattended runs.
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("PIP_NO_INPUT", "1")
    if os.name != "nt":
        env.setdefault("GIT_ASKPASS", "/bin/true")
    return env


def _redact_pip_spec(spec: str) -> str:
    """Strip embedded credentials (e.g. the GitHub token from _github_auth_url)
    before a pip spec is printed or put in an exception message — those land in
    plaintext logs/checkpoints, unlike the subprocess argv itself."""
    return re.sub(r"://x-access-token:[^@]+@", "://x-access-token:***@", spec)


# Packages whose version the whole shared venv depends on. A tier-1 in-process
# install with an exact/bounded version spec for one of these (e.g. a recipe
# needing "transformers==4.27.4") still changes it even without -U, because
# the installed version no longer satisfies the pinned requirement — this is
# exactly how one model's install downgraded transformers out from under
# every other model in the shared venv within a single smoke test. Any recipe
# that actually needs a different version of one of these must go through the
# isolated-env tier instead, never the shared one.
_SHARED_VENV_PROTECTED_PACKAGES = {
    "torch", "torchvision", "torchaudio", "transformers", "numpy",
    "huggingface-hub", "tokenizers", "safetensors",
    # The acceleration engines pin their own torch and are pinned in turn by
    # the CUDA build of it; losing either takes the fast path for the whole
    # catalog with it.
    "vllm", "sglang",
}


_CONSTRAINTS_PATH: Optional[str] = None


def _shared_venv_constraints() -> Optional[str]:
    """A pip constraints file pinning every protected package to what is installed.

    `_protected_package_name` only catches a protected package named *directly*
    on the command line. It does nothing about the far more common case: an
    innocuous-looking install whose dependencies drag one in. `pip install
    moshi` did exactly that here — moshi's torch requirement resolved to 2.9.1,
    which replaced the CUDA 13 build the whole venv was standing on and broke
    torchvision, and therefore every `transformers` model import, for every
    later model in the run.

    A constraints file makes that impossible: pip must either satisfy the pins
    or refuse the install. Refusing is the correct outcome — the solver's next
    tier builds an isolated venv, which is where a model that needs a different
    torch belongs.
    """
    global _CONSTRAINTS_PATH
    if _CONSTRAINTS_PATH and os.path.exists(_CONSTRAINTS_PATH):
        return _CONSTRAINTS_PATH

    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _installed_version

    lines = []
    for name in sorted(_SHARED_VENV_PROTECTED_PACKAGES):
        try:
            lines.append(f"{name}=={_installed_version(name)}")
        except PackageNotFoundError:
            continue
    if not lines:
        return None

    handle, path = tempfile.mkstemp(prefix="hf_tts_constraints_", suffix=".txt")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    _CONSTRAINTS_PATH = path
    return path


def _die_with_parent() -> None:
    """`preexec_fn` making a child of this process die when this process does.

    Lives in `tts_env`, which owns child-process lifetime for the solver; see
    the note there for the incident that made it necessary. Imported lazily
    because `tts_env` is only imported lazily everywhere else in this module.
    """
    from tts_env import die_with_parent

    die_with_parent()


def _protected_package_name(spec: str) -> Optional[str]:
    match = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)", (spec or "").strip())
    if not match:
        return None
    name = match.group(1).lower().replace("_", "-")
    return name if name in _SHARED_VENV_PROTECTED_PACKAGES else None


def _already_satisfied(spec: str) -> bool:
    """True when the installed distributions already meet this requirement.

    This has to run *before* the protected-package check, and the reason is a
    bug that cost a working model. A recipe's `PIP_PACKAGES` is a statement of
    what it imports, not a list of things it wants changed — the hand-written
    Dia recipe declares `transformers`, `torch`, `soundfile`, `numpy` because
    those are exactly what it imports, all four already present in the shared
    venv at versions it is happy with. Three of the four are protected names, so
    `ensure_pip` refused outright, `load_recipe_module` propagated the refusal,
    and `try_load_cached_recipe` — which treats any load failure as evidence of
    a stale machine-written recipe — *deleted the curated file* and had the LLM
    write a worse one. A reviewed recipe was destroyed by declaring its own
    imports honestly.

    Skipping satisfied requirements does not weaken the guard. What the guard
    exists to prevent is a recipe moving a protected package to a different
    version; a spec that the installed version already satisfies asks for no
    move at all, and one that does not (`transformers==4.51`) still falls
    through to the refusal below.

    Anything unparseable — git URLs, local paths, wheels — returns False and is
    left to pip, which is the only thing that can judge them.
    """
    try:
        from packaging.requirements import Requirement
    except ImportError:  # pragma: no cover - packaging is a pip dependency
        return False
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _installed_version

    try:
        req = Requirement(spec)
    except Exception:
        return False
    # `misaki[en]` can be installed while the `en` extra's own dependencies are
    # not, and nothing here can tell. Defer to pip, which is cheap when it has
    # nothing to do.
    if req.extras or req.url:
        return False
    if req.marker is not None and not req.marker.evaluate():
        return True  # not applicable to this interpreter; installing is wrong
    try:
        installed = _installed_version(req.name)
    except PackageNotFoundError:
        return False
    if not req.specifier:
        return True
    return req.specifier.contains(installed, prereleases=True)


def ensure_pip(packages: list[str]) -> None:
    specs = [_pip_install_spec(p) for p in _sanitize_pip_specs(packages)]
    pkgs = [p for p in specs if p not in _PIP_ATTEMPTED]
    if not pkgs:
        return
    # Before the protected check, not after: see `_already_satisfied`.
    satisfied = {p for p in pkgs if _already_satisfied(p)}
    if satisfied:
        _PIP_ATTEMPTED.update(satisfied)
        pkgs = [p for p in pkgs if p not in satisfied]
    if not pkgs:
        return
    protected_hits = [p for p in pkgs if _protected_package_name(p)]
    if protected_hits:
        raise RuntimeError(
            f"refusing to install {protected_hits} into the shared venv — these "
            "packages are protected because changing their version there breaks "
            "every other model. This recipe needs an isolated env instead."
        )
    redacted = [_redact_pip_spec(p) for p in pkgs]
    if not auto_install_enabled():
        raise RuntimeError(
            f"Need packages {redacted} but AUTO_INSTALL_TTS_DEPS=0. "
            f"pip install {' '.join(redacted)}"
        )
    _PIP_ATTEMPTED.update(pkgs)
    print(f"  [hf_tts] installing: {' '.join(redacted)}")
    # No -U: upgrading in the shared env is how one model's requirements break
    # every other model. Version bumps belong in an isolated env.
    constraints = _shared_venv_constraints()
    pins = ["-c", constraints] if constraints else []
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *pins, *pkgs],
            env=_pip_call_env(),
            stdout=sys.stdout,
            stderr=sys.stderr,
            preexec_fn=_die_with_parent,
        )
    except subprocess.CalledProcessError as exc:
        # CalledProcessError.__str__ includes the full argv — redact before it
        # propagates into a caller's log line or gets serialized into a
        # checkpoint/error field, or the raw token leaks there too.
        raise subprocess.CalledProcessError(
            exc.returncode, ["python", "-m", "pip", "install", "-q", *pins, *redacted]
        ) from None
    # New dists aren't visible to import machinery without this in-process.
    importlib.invalidate_caches()


_PIP_SKIP_TOKENS = {
    ".",
    "..",
    "-e",
    "-r",
    "-U",
    "--upgrade",
    "--user",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "setup.py",
}

# Common import-root → pip distribution name
_MODULE_TO_PIP = {
    "speechbrain": "speechbrain",
    "f5_tts": "f5-tts",
    "qwen_tts": "qwen-tts",
    "torchaudio": "torchaudio",
    "soundfile": "soundfile",
    "librosa": "librosa",
    "encodec": "encodec",
    # Upstream triton is Linux-only; the community fork carries the Windows wheels.
    "triton": "triton-windows" if sys.platform == "win32" else "triton",
}

# Packages that only exist as CUDA/C++ source builds. On Windows there is no
# wheel to find at any Python version, so retrying is pure waste — fail loudly
# and immediately instead of burning the LLM retry budget.
_NO_WINDOWS_WHEEL = {
    "mamba_ssm": "mamba-ssm compiles CUDA/C++ kernels and ships no Windows wheels",
    "causal_conv1d": "causal-conv1d compiles CUDA/C++ kernels and ships no Windows wheels",
    "flash_attn": "flash-attn compiles CUDA/C++ kernels and ships no Windows wheels",
    "deepspeed": "deepspeed has no supported Windows inference build",
}

# Names models ask for that aren't PyPI distributions. Left alone, one of these
# poisons the whole install transaction and nothing else gets installed either.
_PIP_ALIASES = {
    "espeak": "espeakng-loader",
    "espeak-ng": "espeakng-loader",
    "espeakng": "espeakng-loader",
    "pytorch": "torch",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "pyyaml": "PyYAML",
}

_BUILD_FAILURE_MARKERS = (
    "microsoft visual c++ 14.0 or greater is required",
    "failed building wheel for",
    "error: metadata-generation-failed",
    "nvcc",
)


class UnsupportedPlatformError(RuntimeError):
    """The model needs something this machine fundamentally cannot provide."""


class HubAccessError(RuntimeError):
    """Hub download refused (gated repo / missing or unauthorized token)."""


# Stdlib module roots must never become pip install targets (e.g. `copy`).
_STDLIB_ROOTS = set(getattr(sys, "stdlib_module_names", ())) | {
    "abc", "ast", "asyncio", "base64", "collections", "copy", "dataclasses",
    "datetime", "enum", "functools", "glob", "hashlib", "http", "importlib",
    "inspect", "io", "itertools", "json", "logging", "math", "multiprocessing",
    "os", "pathlib", "pickle", "platform", "queue", "random", "re", "shutil",
    "signal", "socket", "sqlite3", "string", "struct", "subprocess", "sys",
    "tempfile", "threading", "time", "traceback", "typing", "unittest", "urllib",
    "uuid", "warnings", "weakref", "xml", "zipfile",
}


def _platform_blocker(name: str) -> Optional[str]:
    """Return a reason if `name` (module or package) can't work on this OS."""
    if sys.platform != "win32":
        return None
    key = (name or "").strip().lower().replace("-", "_").split(".")[0]
    return _NO_WINDOWS_WHEEL.get(key)


_HUB_ACCESS_MARKERS = (
    "gatedrepoerror",
    "cannot access gated",
    "access to model",
    "access to repo",
    "not in the authorized list",
    "restricted and you are not",
    "401 client error",
    "403 client error",
    "invalid username or password",
    "invalid credentials",
    "authentication required",
    "must authenticate",
    "please log in",
    "huggingfacehub.errors.gated",
)


def is_hub_access_error(exc: BaseException | str) -> bool:
    """True when the failure is a gated/unauthorized Hub download."""
    if isinstance(exc, HubAccessError):
        return True
    if isinstance(exc, BaseException):
        name = type(exc).__name__.lower()
        if "gated" in name:
            return True
        # Walk the cause chain — huggingface_hub wraps GatedRepoError often.
        cur: Optional[BaseException] = exc
        seen = 0
        while cur is not None and seen < 6:
            n = type(cur).__name__.lower()
            if "gated" in n:
                return True
            text = f"{n}: {cur}".lower()
            if any(m in text for m in _HUB_ACCESS_MARKERS):
                return True
            cur = cur.__cause__ or cur.__context__
            seen += 1
        text = f"{type(exc).__name__}: {exc}".lower()
    else:
        text = str(exc).lower()
    if any(m in text for m in _HUB_ACCESS_MARKERS):
        return True
    # 403 alone is not enough (CDN quirks); require access language nearby.
    if "403" in text and any(
        m in text for m in ("gated", "authorized", "restricted", "access to")
    ):
        return True
    return False


def hub_access_message(hf_model_id: str, exc: Optional[BaseException] = None) -> str:
    mid = normalize_hf_repo_id(hf_model_id)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    token_state = "set" if token else "MISSING"
    detail = ""
    if exc is not None:
        detail = f"\n  Hub said: {type(exc).__name__}: {str(exc).splitlines()[0][:240]}"
    return (
        f"Hugging Face refuses downloads for {mid!r} (gated or unauthorized). "
        f"HF_TOKEN is {token_state}.{detail}\n"
        f"  1. Open https://huggingface.co/{mid} and request/accept access\n"
        f"  2. Put a token for that account in .env as HF_TOKEN "
        f"(or HUGGINGFACE_HUB_TOKEN)\n"
        f"  3. Re-run the pipeline for this model"
    )


def raise_if_hub_access_error(exc: BaseException, hf_model_id: str) -> None:
    """Re-raise as HubAccessError when `exc` is a permanent Hub auth failure."""
    if isinstance(exc, HubAccessError):
        raise exc
    if is_hub_access_error(exc):
        raise HubAccessError(hub_access_message(hf_model_id, exc)) from exc


def assert_hub_download_access(hf_model_id: str) -> None:
    """Probe a tiny non-card file so gated 403s fail before any recipe work.

    Model cards / README are often public on gated repos; `.gitattributes` and
    weights are not. Probing README would false-pass.
    """
    mid = normalize_hf_repo_id(hf_model_id)
    if not mid or os.path.isdir(mid):
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    last_exc: Optional[BaseException] = None
    for filename in (".gitattributes", "config.json", "model_index.json"):
        try:
            hf_hub_download(repo_id=mid, filename=filename, token=token)
            return
        except Exception as exc:
            last_exc = exc
            if is_hub_access_error(exc):
                print(f"  [hf_tts] Hub access denied for {mid} - aborting auto-wire")
                raise HubAccessError(hub_access_message(mid, exc)) from exc
            msg = str(exc).lower()
            # Try the next probe file on 404 / missing entry.
            if "404" in msg or "entry not found" in msg or "not found" in msg:
                continue
            # Non-access failure on the probe: don't block; later stages report it.
            return
    if last_exc is not None and is_hub_access_error(last_exc):
        raise HubAccessError(hub_access_message(mid, last_exc)) from last_exc


def scan_for_platform_blocker(text: str) -> Optional[str]:
    """Spot an unfixable native-build dependency anywhere in an error/traceback."""
    if sys.platform != "win32" or not text:
        return None
    low = text.lower()
    for key, reason in _NO_WINDOWS_WHEEL.items():
        if key in low or key.replace("_", "-") in low:
            return reason
    if any(marker in low for marker in _BUILD_FAILURE_MARKERS):
        return (
            "a dependency has no prebuilt Windows wheel and failed to compile "
            "from source (needs MSVC build tools / CUDA toolkit)"
        )
    return None


#: Installer flags a recipe may attach to a single requirement, as in
#: `"xcodec2==0.1.5 --no-deps"`. Deliberately tiny: this list is applied to
#: LLM-authored recipes too, and anything that could redirect the resolver —
#: `--index-url`, `--find-links`, `--extra-index-url` — would turn a
#: hallucinated string into an arbitrary package source. `tts_env.install`
#: pulls flagged specs out of the batch and installs them one at a time.
_PIP_ALLOWED_FLAGS = frozenset({"--no-deps", "--pre", "--no-build-isolation"})


def _sanitize_pip_specs(packages: list[str]) -> list[str]:
    out, seen = [], set()
    for raw in packages or []:
        tok = (raw or "").strip().strip("\"'")
        if not tok or tok in _PIP_SKIP_TOKENS:
            continue
        flags: list[str] = []
        if " " in tok:
            head, *rest = tok.split()
            if rest and all(f in _PIP_ALLOWED_FLAGS for f in rest):
                tok, flags = head, rest
            else:
                # A space that is not an approved flag means the "package" is
                # prose — a README line, an apt command — not a requirement.
                continue
        if tok.endswith(".txt") or tok.endswith(".toml") or tok.endswith(".py"):
            continue
        if tok.startswith("-"):
            continue
        # reject local paths / editable markers
        if tok in (".", "./") or tok.startswith("./") or tok.startswith("../"):
            continue
        if "/" in tok and not tok.startswith("git+"):
            # org/model is not a pip package
            continue
        if "github.com/user-attachments/assets" in tok.lower():
            # Placeholder/non-repo links from rendered README assets.
            continue
        if not re.match(
            r"^(?:git\+https?://\S+|[A-Za-z0-9][A-Za-z0-9_.\-]*(?:\[[^\]]+\])?(?:[<>=!~]=?[^,\s]+(?:,[<>=!~]=?[^,\s]+)*)?)$",
            tok,
        ):
            continue
        tok = _PIP_ALIASES.get(tok.lower(), tok)
        # Bare stdlib names (`copy`, `json`, …) are never PyPI packages.
        bare = re.split(r"[<>=!~\[]", tok, maxsplit=1)[0].strip().lower().replace("-", "_")
        if bare in _STDLIB_ROOTS and not tok.startswith("git+"):
            continue
        spec = " ".join([tok, *flags])
        if spec not in seen:
            seen.add(spec)
            out.append(spec)
    return out


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def register_git_hints(urls: list[str], module: Optional[str] = None) -> None:
    """Remember candidate git repos (from a model README) for install fallback."""
    key = module or "*"
    existing = _GIT_HINTS.setdefault(key, [])
    for u in urls:
        if u not in existing:
            existing.append(u)


def ensure_import(module: str, pip_spec: Optional[str] = None) -> Any:
    """Import module (dotted ok); pip-install on ImportError.

    Handles two real-world traps:
    - PyPI stubs: `pip install <name>` succeeds but provides no module (e.g.
      'zonos' on PyPI is an empty placeholder) -> install from git URLs found
      in the model README.
    - Broken packaging: the git wheel installs but drops subpackages (e.g.
      Zyphra/Zonos ships only top-level files, so 'zonos.backbone' is missing)
      -> clone the repo and import it from source via sys.path.
    """
    root = module.split(".")[0]
    if _module_available(module):
        return importlib.import_module(module)

    blocker = _platform_blocker(root)
    if blocker:
        raise UnsupportedPlatformError(f"{module!r} is unavailable here: {blocker}")

    spec = pip_spec or _MODULE_TO_PIP.get(root, root.replace("_", "-"))
    try:
        ensure_pip([spec])
    except Exception as exc:
        print(f"  [hf_tts] pip install {spec} failed: {exc}")
    if _module_available(module):
        return importlib.import_module(module)

    # PyPI name didn't provide the module — try git candidates from README.
    candidates = list(_GIT_HINTS.get(root, [])) + list(_GIT_HINTS.get("*", []))
    for url in candidates:
        git_spec = url if url.startswith("git+") else f"git+{url}"
        if not git_spec.endswith(".git"):
            git_spec = git_spec.rstrip("/") + ".git"
        try:
            print(f"  [hf_tts] module {module!r} missing after pip; trying {git_spec}")
            ensure_pip([git_spec])
        except Exception as exc:
            print(f"  [hf_tts] git install failed: {exc}")
            continue
        if _module_available(module):
            return importlib.import_module(module)

    # Wheel builds can silently omit subpackages — import from a source clone.
    if _git_source_fallback(module, candidates):
        return importlib.import_module(module)

    raise RuntimeError(
        f"module {module!r} is not importable even after installing {spec!r}"
        + (f" and git candidates {candidates}" if candidates else "")
        + ". The PyPI name may not match; check the model README install steps."
    )


# Top-level names that a `git_src` checkout must not take over implicitly.
#
# Deliberately not "every installed package": `git_src` holds the ChatTTS,
# MeloTTS, OuteTTS and Dia checkouts precisely so their recipes can import from
# them, and each of those names is also an installed distribution here from some
# earlier attempt. What is different about the list below is that a recipe
# *pins* these — `transformers==4.51.3`, `openai-whisper`, `vocos` — and the pin
# is the thing that makes the model work. A clone of main silently replacing the
# pinned copy is never what a recipe meant, only what it got.
_UNSHADOWABLE = frozenset({
    "accelerate", "diffusers", "flash_attn", "huggingface_hub", "numpy", "peft",
    "sglang", "tokenizers", "torch", "torchaudio", "transformers", "vllm",
    "vocos", "whisper",
})


def _shadows_pinned_package(clone: Path) -> Optional[str]:
    """The pinned top-level name this checkout would take over, if any."""
    for base in (clone, clone / "src"):
        if not base.is_dir():
            continue
        try:
            children = list(base.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name in _UNSHADOWABLE and (child / "__init__.py").is_file():
                return child.name
    return None


def source_clone_dirs(only: Optional[Sequence[str]] = None) -> list[str]:
    """Every directory a cloned repo's packages can be imported from.

    The checkout root and its `src/`, because the two layouts are equally common
    and a recipe worker that only has the root cannot see a src-layout package
    at all — plus each immediate child of `third_party/`, which is where these
    projects put a vendored submodule they import by bare name. CosyVoice's
    `from matcha.models.components.decoder import ...` only resolves if
    `third_party/Matcha-TTS` is itself on the path; the clone root is not
    enough, and neither is `src`.

    `only` restricts the result to the named checkouts, and it exists because
    the unrestricted list is a name collision waiting to happen: eight of the
    clones on this box ship a top-level `utils.py`, four a `models.py`, five a
    `tools/`. Handing all of them to every worker makes `import utils` resolve
    to whichever clone sorts last, which is how MARS5 came to import
    Bert-VITS2's `utils` and fail with `cannot import name 'init_weights'`. A
    recipe declares `SOURCE_CLONES = ["mars5-tts"]` — or `[]` for none, which is
    right for any recipe that puts its own checkout on the path — and gets a
    deterministic path. Recipes that do not declare it keep the old behaviour,
    because a machine-authored recipe has no idea which clone it needs.

    One collision is never tolerable, though, declared or not: a checkout whose
    top-level package has the same name as an *installed* one. `git_src` holds a
    clone of `transformers` (a README's "install from source" link, followed by
    `_git_source_fallback`), and putting `transformers/src` on the path makes
    every recipe that carefully pins `transformers==4.51.3` import main instead —
    which fails at `from huggingface_hub import is_offline_mode`, a symbol that
    version does not have. Resolve pass 5 lost CosyVoice ×3, Spark-TTS and
    StyleTTS2 to exactly that, all with an identical traceback that never
    mentions the clone. So in the unrestricted mode those checkouts are skipped
    and the reason is printed. A recipe that names one in `SOURCE_CLONES` still
    gets it: shadowing on purpose is a legitimate thing to want, and having said
    so is the difference.
    """
    root = recipe_dir().parent / "git_src"
    if not root.is_dir():
        return []
    wanted = None if only is None else {str(name) for name in only}
    if wanted is not None:
        missing = sorted(name for name in wanted if not (root / name).is_dir())
        if missing:
            # Not fatal: the recipe may clone it itself on first load. Worth
            # saying out loud, because the alternative symptom is an ImportError
            # several hundred lines into someone else's package.
            print(f"  [hf_tts] SOURCE_CLONES names {', '.join(missing)}, "
                  f"which {'is' if len(missing) == 1 else 'are'} not in {root}")
    dirs: list[str] = []
    for clone in sorted(root.iterdir()):
        if not clone.is_dir():
            continue
        if wanted is not None and clone.name not in wanted:
            continue
        if wanted is None:
            shadowed = _shadows_pinned_package(clone)
            if shadowed is not None:
                print(f"  [hf_tts] skipping clone {clone.name}: it would shadow "
                      f"the pinned {shadowed!r}; name it in SOURCE_CLONES if "
                      f"that is what you want")
                continue
        dirs.append(str(clone))
        if (clone / "src").is_dir():
            dirs.append(str(clone / "src"))
        vendored = clone / "third_party"
        if vendored.is_dir():
            dirs.extend(
                str(child) for child in sorted(vendored.iterdir()) if child.is_dir()
            )
    return dirs


def prime_source_clones() -> None:
    """Put earlier source clones back on sys.path.

    A cached recipe that only works against a cloned repo would otherwise look
    broken on a cold start and get regenerated for nothing.
    """
    for path in source_clone_dirs():
        if path not in sys.path:
            sys.path.insert(0, path)


def _init_submodules(dest: Path) -> None:
    """Fill in any empty submodule of an existing clone. Cheap and idempotent.

    The clone below now asks for submodules, but the checkouts made before it
    did are still on disk and still broken, and nothing else would ever repair
    them: `clone_source_repo` returns early on `.git` existing, so a CosyVoice
    checkout with an empty `third_party/Matcha-TTS` would stay empty forever.
    Failures are ignored — a repo with no submodules is the normal case, and one
    whose submodule is unreachable should fail at import with a message about
    what is missing, not here with a message about git.
    """
    if not (dest / ".gitmodules").is_file():
        return
    try:
        listing = subprocess.run(
            ["git", "-C", str(dest), "submodule", "status"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except Exception:
        return
    # A leading '-' on a status line means "recorded, never checked out".
    if not any(line.startswith("-") for line in listing.splitlines()):
        return
    print(f"  [hf_tts] initialising submodules in {dest.name}")
    try:
        subprocess.check_call(
            ["git", "-C", str(dest), "submodule", "update", "--init",
             "--recursive", "--depth", "1"],
            env=_pip_call_env(), stdout=sys.stdout, stderr=sys.stderr,
            preexec_fn=_die_with_parent, timeout=900,
        )
    except Exception as exc:
        print(f"  [hf_tts] submodule init soft-fail for {dest.name}: {exc}")


def clone_source_repo(url: str, *, reason: str = "") -> Optional[Path]:
    """Check a git URL out under `git_src`, or None. Idempotent.

    `pip install git+…` only works on a repo that is packaged, and a good number
    of TTS projects are not: Step-Audio and GLM-TTS are directories of modules
    with a `requirements.txt` and no `pyproject.toml` at all. Cloning is the only
    way to use them, and `source_clone_dirs()` is already on every recipe
    worker's path, so a checkout here is importable everywhere a recipe runs.
    """
    plain = url[4:] if url.startswith("git+") else url
    plain = plain[:-4] if plain.endswith(".git") else plain
    if "github.com/user-attachments/assets" in plain.lower():
        return None
    base = recipe_dir().parent / "git_src"
    base.mkdir(parents=True, exist_ok=True)
    dest = base / plain.rstrip("/").split("/")[-1]
    if (dest / ".git").exists():
        _init_submodules(dest)
        return dest
    print(f"  [hf_tts] cloning {plain} for source import{f' ({reason})' if reason else ''}")
    try:
        subprocess.check_call(
            # Submodules, because a TTS repo that vendors one usually cannot be
            # imported without it. CosyVoice is the expensive example: its whole
            # flow decoder is `from matcha.models.components...`, `matcha` lives
            # only in `third_party/Matcha-TTS`, and a plain `--depth 1` clone
            # leaves that directory empty — so all three CosyVoice rows, 155 of
            # the run's hours, failed every pass on `No module named 'matcha'`
            # with a checkout sitting right there that looked complete.
            # `--shallow-submodules` keeps the cost at one commit each.
            ["git", "clone", "--depth", "1", "--recurse-submodules",
             "--shallow-submodules", _github_auth_url(plain), str(dest)],
            env=_pip_call_env(), stdout=sys.stdout, stderr=sys.stderr,
            preexec_fn=_die_with_parent,
        )
    except Exception as exc:
        print(f"  [hf_tts] clone failed: {exc}")
        shutil.rmtree(dest, ignore_errors=True)
        return None
    return dest


def _git_source_fallback(module: str, candidates: list[str]) -> bool:
    """Clone candidate repos and import the package straight from source."""
    root = module.split(".")[0]
    for url in candidates:
        dest = clone_source_repo(url, reason="wheel is broken")
        if dest is None:
            continue
        for parent in (dest, dest / "src"):
            pkg_dir = parent / root
            # Accept namespace packages too (no __init__.py, e.g. Zyphra/Zonos).
            if not pkg_dir.is_dir() and not (parent / f"{root}.py").exists():
                continue
            p = str(parent)
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
            # Drop any half-imported broken-dist modules so the clone wins.
            for key in [k for k in list(sys.modules) if k == root or k.startswith(root + ".")]:
                del sys.modules[key]
            importlib.invalidate_caches()
            if _module_available(module):
                print(f"  [hf_tts] importing {root!r} from source clone {p}")
                return True
    return False


def _missing_module_from_exc(exc: BaseException) -> Optional[str]:
    msg = str(exc)
    m = re.search(r"No module named ['\"]([A-Za-z0-9_.]+)['\"]", msg)
    if m:
        return m.group(1)
    if isinstance(exc, ImportError) and getattr(exc, "name", None):
        return str(exc.name)
    return None


_INSTALL_HINT_RE = re.compile(
    r"(?:pip\s+install\s+|please\s+install\s+)([A-Za-z][A-Za-z0-9_.\-]{2,40})"
    r"|\b([A-Za-z][A-Za-z0-9_.\-]{2,40})\s+is\s+required\b",
    re.IGNORECASE,
)

# Words these messages use that are obviously not packages.
_HINT_STOPWORDS = {
    "python", "this", "that", "which", "package", "module", "library",
    "argument", "parameter", "value", "input", "output", "the", "a", "an", "it",
}


def _package_hint_from_error(text: str) -> Optional[str]:
    """Pull a package name out of a 'please install X' / 'X is required' message.

    Libraries routinely signal an optional dependency this way rather than
    raising ModuleNotFoundError — torchaudio's "TorchCodec is required for
    save_with_torchcodec", for instance.
    """
    for match in _INSTALL_HINT_RE.finditer(text or ""):
        name = (match.group(1) or match.group(2) or "").strip(" .,'\"").lower()
        if name and name not in _HINT_STOPWORDS:
            return name
    return None


def _forget_traceback(exc: BaseException) -> None:
    """Break an exception's frame references.

    A traceback pins every frame it passed through, including the one holding a
    multi-gigabyte model. On a small GPU that alone makes the next retry OOM.
    """
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        nxt = cur.__cause__ or cur.__context__
        cur.__traceback__ = None
        cur.__cause__ = None
        cur.__context__ = None
        cur = nxt


def _heal_espeak() -> bool:
    """Wire espeak-ng for phonemizer via the bundled-DLL pip package."""
    try:
        ensure_pip(["espeakng-loader"])
        import espeakng_loader

        lib = str(espeakng_loader.get_library_path())
        data = Path(str(espeakng_loader.get_data_path()))
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = lib
        # espeak-ng resolves $ESPEAK_DATA_PATH/espeak-ng-data
        os.environ["ESPEAK_DATA_PATH"] = str(
            data.parent if data.name == "espeak-ng-data" else data
        )
        try:
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_library(lib)
            if hasattr(EspeakWrapper, "set_data_path"):
                EspeakWrapper.set_data_path(str(data))
            else:
                EspeakWrapper.data_path = str(data)
        except Exception:
            pass
        print("  [hf_tts] wired espeak-ng via espeakng-loader")
        return True
    except Exception as exc:
        print(f"  [hf_tts] espeak heal failed: {exc}")
        return False


def ensure_torch_compile_safe() -> None:
    """Turn torch.compile into a no-op when the machine can't compile kernels.

    Inductor shells out to a C++ compiler; on Windows without MSVC's cl.exe any
    model that calls torch.compile dies with InvalidCxxCompiler. Eager mode is
    slower but actually runs. The env var is inherited by isolated workers.
    """
    if os.getenv("TORCHDYNAMO_DISABLE"):
        return
    if sys.platform == "win32" and not shutil.which("cl"):
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        print("  [hf_tts] no MSVC cl.exe found; running models eagerly "
              "(TORCHDYNAMO_DISABLE=1)")


def ensure_espeak_ready() -> None:
    """Wire espeak-ng up front when a phonemizer-based stack is in play.

    Windows has no system espeak-ng, and the env vars set here are inherited by
    isolated recipe subprocesses — reactive healing inside the parent would
    never reach them.
    """
    if os.getenv("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return
    try:
        from phonemizer.backend import EspeakBackend

        if EspeakBackend.is_available():
            return
    except Exception:
        pass
    _heal_espeak()


def try_heal_runtime_error(exc: BaseException) -> bool:
    """Best-effort automatic recovery from environment problems.

    Returns True when something was fixed and the failed call is worth retrying.
    Raises UnsupportedPlatformError / HubAccessError when the cause is known to
    be unfixable, so callers abandon their retry loop instead of grinding
    through it.
    """
    if isinstance(exc, (UnsupportedPlatformError, HubAccessError)):
        raise exc
    if is_hub_access_error(exc):
        raise HubAccessError(
            "Hugging Face refused the download (gated or unauthorized). "
            "Accept access on the model page and set HF_TOKEN, then retry."
        ) from exc
    blocker = scan_for_platform_blocker(f"{exc}\n{traceback.format_exc()}")
    if blocker:
        raise UnsupportedPlatformError(blocker) from exc
    low = str(exc).lower()
    if "inductor" in low or "cl is not found" in low or "cxxcompiler" in low:
        if not os.getenv("TORCHDYNAMO_DISABLE"):
            os.environ["TORCHDYNAMO_DISABLE"] = "1"
            print("  [hf_tts] torch.compile unavailable; falling back to eager")
            return True
        return False
    if "out of memory" in low:
        print("  [hf_tts] GPU out of memory; releasing cache and retrying")
        free_accelerator_memory()
        return True
    if not auto_install_enabled():
        return False
    missing = _missing_module_from_exc(exc)
    if missing:
        print(f"  [hf_tts] healing missing module {missing!r}")
        try:
            ensure_import(missing)
            return True
        except UnsupportedPlatformError:
            raise
        except Exception as inner:
            print(f"  [hf_tts] module heal failed: {inner}")
            return False
    if "espeak" in low:
        return _heal_espeak()
    hinted = _package_hint_from_error(str(exc))
    if hinted:
        print(f"  [hf_tts] error asks for {hinted!r}; installing")
        try:
            ensure_pip([hinted])
            return True
        except Exception as inner:
            print(f"  [hf_tts] hinted install failed: {inner}")
    return False


def _pick_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Hub context
# ---------------------------------------------------------------------------

def fetch_hub_context(hf_model_id: str) -> dict:
    ctx: dict[str, Any] = {
        "hf_model_id": hf_model_id,
        "library_name": None,
        "pipeline_tag": None,
        "tags": [],
        "readme": "",
        "siblings": [],
        "config_model_type": None,
        "pip_hints": [],
        "code_blocks": [],
    }
    try:
        from huggingface_hub import HfApi, hf_hub_download

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
        api = HfApi(token=token)
        info = api.model_info(hf_model_id)
        card = getattr(info, "cardData", None) or {}
        if not isinstance(card, dict):
            card = {}
        ctx["library_name"] = getattr(info, "library_name", None) or card.get("library_name")
        ctx["pipeline_tag"] = getattr(info, "pipeline_tag", None)
        ctx["tags"] = list(getattr(info, "tags", None) or [])
        ctx["siblings"] = [
            getattr(s, "rfilename", None) or str(s)
            for s in (getattr(info, "siblings", None) or [])
        ][:50]
        try:
            readme_path = hf_hub_download(
                repo_id=hf_model_id, filename="README.md", token=token
            )
            text = Path(readme_path).read_text(encoding="utf-8", errors="replace")
            if text.startswith("---"):
                parts = text.split("---", 2)
                if len(parts) >= 3:
                    text = parts[2]
            ctx["readme"] = text[:14000]
            ctx["code_blocks"] = [
                m.group(1).strip()
                for m in re.finditer(r"```(?:python)?\s*([\s\S]*?)```", text)
                if len(m.group(1).strip()) > 40
            ][:8]
            pip_from_text = _pip_hints_from_text(text)
            pip_from_imports = _pip_hints_from_imports(ctx["code_blocks"])
            ctx["pip_hints"] = _sanitize_pip_specs(pip_from_text + pip_from_imports)
            # GitHub repos referenced in the card — install fallback when a
            # same-named PyPI package turns out to be a stub.
            ctx["github_urls"] = list(dict.fromkeys(
                m.group(0).rstrip(").,")
                for m in re.finditer(
                    r"https://github\.com/[\w.\-]+/[\w.\-]+", text
                )
            ))[:6]
        except Exception as exc:
            ctx["readme"] = f"(README unavailable: {exc})"
        try:
            cfg_path = hf_hub_download(
                repo_id=hf_model_id, filename="config.json", token=token
            )
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            ctx["config_model_type"] = cfg.get("model_type")
            # architectures can hint Auto class
            ctx["architectures"] = cfg.get("architectures") or []
        except Exception:
            ctx["architectures"] = []
    except Exception as exc:
        ctx["readme"] = f"(Hub metadata unavailable: {exc})"
        ctx["architectures"] = []
    return ctx


def _pip_hints_from_text(text: str) -> list[str]:
    """Extract only real PyPI specs from README install lines (never -r / . / requirements)."""
    hints: list[str] = []
    for m in re.finditer(
        r"(?:pip|uv\s+pip)\s+install\s+([^\n`]+)", text, flags=re.IGNORECASE
    ):
        rest = m.group(1).strip()
        # Skip editable / requirements-file installs (training instructions)
        if re.search(r"(?:^|\s)(?:-r|-e)(?:\s|$)", rest) or rest.strip() in (".", "-e ."):
            continue
        for tok in rest.split():
            tok = tok.strip().strip("\"'")
            hints.extend(_sanitize_pip_specs([tok]))
    return _sanitize_pip_specs(hints)[:8]


def _pip_hints_from_imports(code_blocks: list[str]) -> list[str]:
    roots = set()
    for block in code_blocks or []:
        for m in re.finditer(
            r"^(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", block, flags=re.MULTILINE
        ):
            roots.add(m.group(1))
    skip = {
        "torch", "numpy", "os", "sys", "re", "json", "typing", "pathlib",
        "tempfile", "transformers", "datasets", "PIL", "cv2",
    } | _STDLIB_ROOTS
    specs = []
    for root in sorted(roots):
        if root in skip or root.lower() in skip:
            continue
        specs.append(_MODULE_TO_PIP.get(root, root.replace("_", "-")))
    return _sanitize_pip_specs(specs)


# ---------------------------------------------------------------------------
# Recipe module load / validate
# ---------------------------------------------------------------------------

def _validate_recipe_source(source: str) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise RuntimeError(f"recipe syntax error: {exc}") from exc
    banned_roots = {"ctypes", "socket", "subprocess"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for name in names:
                root = (name or "").split(".")[0]
                if root in banned_roots:
                    raise RuntimeError(f"recipe bans import {root}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("system", "popen", "exec", "eval", "compile"):
                raise RuntimeError(f"recipe bans bare call {node.func.id}()")


def _extract_code_block(text: str) -> str:
    text = (text or "").strip()
    fence = re.search(r"```(?:python)?\s*([\s\S]*?)```", text)
    if fence:
        return fence.group(1).strip()
    return text


def _parse_pip_packages_literal(source: str) -> list[str]:
    m = re.search(r"PIP_PACKAGES\s*=\s*(\[[^\]]*\])", source)
    if not m:
        return []
    try:
        val = ast.literal_eval(m.group(1))
        return list(val) if isinstance(val, (list, tuple)) else []
    except Exception:
        return []


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a same-directory temp file + os.replace (atomic on POSIX and
    Windows for same-volume renames), so a concurrent reader (a sibling
    worker process on the same machine, resolving the same brand-new model at
    the same time) always sees either the complete old content or the
    complete new content — never a torn/partial write. Plain path.write_text
    has no such guarantee, and try_load_cached_recipe's own except-branch
    unlinks a recipe it fails to load, which a second process could be
    mid-write on concurrently."""
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def generated_recipe_path(hf_model_id: str) -> Path:
    """Where a machine-written recipe goes when a curated one owns the slug.

    Inert to every lookup in this module — `_cached_recipe_source` and
    `try_load_cached_recipe` both go through `recipe_path`, which is the bare
    slug — so a draft parked here is readable by the worker that has to exec it
    and invisible to the next run's tier 0.
    """
    return recipe_dir() / f"{_slug(hf_model_id)}.generated.py"


def write_recipe(hf_model_id: str, source: str) -> Path:
    """Validate and persist a recipe, returning its path.

    A generated recipe never lands on a curated slug. `_llm_recipe_runtime`
    calls this for every draft it tries, so without the diversion below the
    first LLM attempt for a model we curate overwrites the reviewed file, and
    the attempt's own failure handler then deletes what is left. That is how
    `Zyphra_Zonos-v0.1-transformer.py` disappeared from the cache while its
    `.curated` marker stayed behind — the marker is the sole reason the slug is
    reserved, and it was consulted in exactly one of the three places that
    write to it.
    """
    path = recipe_path(hf_model_id)
    curated = is_curated_recipe(hf_model_id)
    current = None
    if curated:
        try:
            current = path.read_text(encoding="utf-8")
        except OSError:
            current = None

    # `_validate_recipe_source` sandboxes *machine-written* code. Re-writing a
    # curated recipe with its own bytes is not a write at all, and putting the
    # ban list in its way costs more than it protects: MaskGCT's recipe has to
    # `git clone` Amphion, which needs `subprocess`, and the refusal surfaced
    # as `isolated cached recipe failed: recipe bans import subprocess` — after
    # which the solver quietly demoted a reviewed recipe to an LLM first draft.
    # Anything that is not byte-identical to the reviewed file is still
    # untrusted and still validated.
    if not (curated and current == source):
        _validate_recipe_source(source)

    if curated:
        if current != source:
            path = generated_recipe_path(hf_model_id)
            print(f"  [hf_tts] {hf_model_id} has a curated recipe; writing this "
                  f"generated one to {path.name} instead of over it")
            _atomic_write_text(path, source)
            return path
    _atomic_write_text(path, source)
    _atomic_write_text(
        meta_path(hf_model_id),
        json.dumps({"hf_model_id": hf_model_id, "bytes": len(source)}, indent=2),
    )
    return path


def load_recipe_module(hf_model_id: str, source: str) -> dict:
    path = write_recipe(hf_model_id, source)

    # Install declared packages BEFORE exec (imports often run at module top).
    packages = _sanitize_pip_specs(_parse_pip_packages_literal(source))
    if packages:
        ensure_pip(packages)

    def _exec_ns() -> dict:
        ns: dict[str, Any] = {"__name__": f"tts_recipe_{_slug(hf_model_id)}"}
        exec(compile(source, str(path), "exec"), ns, ns)  # noqa: S102
        return ns

    try:
        ns = _exec_ns()
    except Exception as exc:
        missing = _missing_module_from_exc(exc)
        if missing and auto_install_enabled():
            print(f"  [hf_tts] recipe import miss {missing!r}; installing…")
            ensure_import(missing)
            ns = _exec_ns()
        else:
            raise

    if "load" not in ns or "synthesize" not in ns:
        raise RuntimeError("recipe must define load() and synthesize()")

    # Also honor PIP_PACKAGES assigned dynamically
    more = _sanitize_pip_specs(list(ns.get("PIP_PACKAGES") or []))
    if more:
        ensure_pip(more)
    return ns


def _cached_recipe_source(hf_model_id: str) -> Optional[str]:
    """The cached recipe's text, without importing or installing anything.

    Read separately from `try_load_cached_recipe` so the caller can inspect a
    recipe's directives — chiefly `ISOLATED_ENV` — before deciding whether
    running it in this interpreter is even allowed.
    """
    path = recipe_path(hf_model_id)
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


# Written beside a recipe by `axory.recipes.sync()` to mark it as hand-written.
# Its only job is to stop the deletion below.
CURATED_MARKER_SUFFIX = ".curated"


def is_curated_recipe(hf_model_id: str) -> bool:
    """Whether the cached recipe for this id was placed there by a human.

    A marker file rather than an import of `axory.recipes`, because this module
    is the lower layer of the two and must stay usable on its own.
    """
    return recipe_path(hf_model_id).with_suffix(CURATED_MARKER_SUFFIX).is_file()


def try_load_cached_recipe(hf_model_id: str) -> Optional[dict]:
    path = recipe_path(hf_model_id)
    if not path.is_file():
        return None
    try:
        return load_recipe_module(hf_model_id, path.read_text(encoding="utf-8"))
    except Exception as exc:
        # Deleting is right for a generated recipe — it is disposable by
        # definition and the failure usually means it was written against a
        # package version that has since moved. It is wrong for a hand-written
        # one: the failure is far more likely to be environmental (a package
        # not installed yet, a Hub outage, an install refused for a reason that
        # is itself a bug), and the cost of guessing wrong is a reviewed recipe
        # replaced by an LLM's first draft. Leave it, and let the caller fall
        # through to the tiers below; the next run gets another chance at it.
        if is_curated_recipe(hf_model_id):
            print(f"  [hf_tts] curated recipe for {hf_model_id} failed to load "
                  f"({exc}); keeping it and falling through")
            return None
        print(f"  [hf_tts] cached recipe unusable ({exc}); regenerating")
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        return None


def probe_voice_id() -> str:
    """The `voice_id` the probe should use: a reference clip path, or "default".

    Zero-shot cloning models are not optional about their reference audio.
    VibeVoice's processor accepts `voice_samples=None` and then dereferences the
    resulting `None` three frames into `generate()`; probing it with "default"
    measures nothing but an AttributeError, and the model gets written off as
    unloadable when it works perfectly well the way it is actually used.

    The caller — which is the only party that knows whether this model clones
    and which languages have reference audio — sets `AXORY_PROBE_VOICE_ID`. An
    environment variable rather than an argument because the probe also runs
    inside isolated venvs, on the far side of a subprocess boundary that carries
    the environment and nothing else.
    """
    candidate = (os.getenv("AXORY_PROBE_VOICE_ID") or "").strip()
    if candidate and os.path.isfile(candidate):
        return candidate
    return "default"


def _reject_non_speech(path: str, label: str) -> None:
    """Refuse a probe clip that is silence or a constant tone.

    "Wrote a file bigger than 256 bytes at a plausible sample rate" was the
    entire bar, and an LLM-authored StyleTTS2 recipe cleared it with a
    `MockStyleTTS2Model` that returned three seconds of a 440 Hz sine. It was
    only caught downstream by `axory.audio.validate`, one layer after the
    solver had already declared the model resolved and cached the recipe.

    Two cheap tests, both of which real speech passes comfortably: it must not
    be near-silent, and its short-window energy must actually vary. A pure tone
    has a flat envelope; speech has syllables. Deliberately loose — this is a
    fraud detector, not a quality metric — and it fails open if soundfile or
    numpy are not importable in this interpreter, because a missing dependency
    is not evidence against the model.
    """
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return
    try:
        data, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return
    samples = data.mean(axis=1)
    if samples.size < 16:
        raise RuntimeError(f"{label} probe wrote {samples.size} samples")

    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < 1e-4:
        raise RuntimeError(f"{label} probe produced silence (rms {rms:.2e})")

    # 50 ms windows: long enough to span a pitch period at any speaking voice,
    # short enough that a syllable boundary lands inside one.
    window = max(1, int(rate * 0.05))
    frames = samples.size // window
    if frames < 4:
        return
    energy = np.sqrt(np.mean(
        np.square(samples[:frames * window].reshape(frames, window),
                  dtype=np.float64), axis=1))
    spread = float(energy.std() / max(float(energy.mean()), 1e-12))
    if spread < 0.05:
        raise RuntimeError(
            f"{label} probe produced a constant-envelope signal "
            f"(energy spread {spread:.3f}); this is a tone or noise, not speech"
        )


def probe_synthesize(
    synthesize_fn: Callable,
    runtime: Any,
    *,
    label: str,
) -> None:
    """Fail fast if a backend cannot produce a real WAV."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sr = synthesize_fn(
            runtime,
            "Hello, this is a short synthesis probe.",
            path,
            voice_id=probe_voice_id(),
            language="Auto",
        )
        if not os.path.isfile(path) or os.path.getsize(path) < 256:
            raise RuntimeError(f"{label} probe wrote no usable WAV")
        if sr is not None and int(sr) < 1000:
            raise RuntimeError(f"{label} probe returned suspicious sample_rate={sr}")
        _reject_non_speech(path, label)
        print(f"  [hf_tts] probe OK via {label} (sr={sr})")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Generic transformers probes (no model-family hardcoding)
# ---------------------------------------------------------------------------

def _pipeline_runtime(hf_model_id: str, device: str):
    from transformers import pipeline

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or True
    pipe_device = 0 if device.startswith("cuda") else -1
    model_ref = materialize_for_load(hf_model_id)
    try:
        pipe = pipeline(
            "text-to-speech",
            model=model_ref,
            device=pipe_device,
            trust_remote_code=True,
            token=token,
        )
    except TypeError:
        pipe = pipeline(
            "text-to-speech",
            model=model_ref,
            device=pipe_device,
            trust_remote_code=True,
        )

    def synthesize(runtime, text, out_wav, *, voice_id="default", language="Auto"):
        try:
            out = runtime(text)
        except TypeError:
            out = runtime({"text": text})
        if isinstance(out, list) and out:
            out = out[0]
        if not isinstance(out, dict):
            raise RuntimeError(f"unexpected pipeline out: {type(out)}")
        audio = out.get("audio")
        sr = out.get("sampling_rate") or out.get("sample_rate")
        if audio is None or sr is None:
            raise RuntimeError(f"pipeline missing audio keys: {list(out)}")
        import numpy as np
        from scipy.io.wavfile import write as write_wav

        arr = np.asarray(audio)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.dtype != np.int16:
            arr = (np.clip(arr.astype(np.float32), -1, 1) * 32767).astype(np.int16)
        write_wav(out_wav, int(sr), arr)
        return int(sr)

    return {"kind": "pipeline", "runtime": pipe, "synthesize": synthesize}


def _auto_model_runtime(hf_model_id: str, device: str, hub_ctx: dict):
    """Generic Auto* path: works for chat-template audio models (Higgs-like) etc."""
    import torch
    from transformers import AutoConfig, AutoProcessor

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    kwargs = {"trust_remote_code": True}
    if token:
        kwargs["token"] = token

    model_ref = materialize_for_load(hf_model_id)
    config = AutoConfig.from_pretrained(model_ref, **kwargs)
    processor = AutoProcessor.from_pretrained(model_ref, **kwargs)

    # Prefer architecture class from config when importable
    model = None
    archs = list(getattr(config, "architectures", None) or hub_ctx.get("architectures") or [])
    errors = []
    for arch in archs:
        try:
            import transformers as tf

            cls = getattr(tf, arch, None)
            if cls is None:
                # try models submodule lookup via auto
                continue
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            load_kw = {**kwargs, "torch_dtype": dtype}
            if device.startswith("cuda"):
                load_kw["device_map"] = "auto"
            model = cls.from_pretrained(model_ref, **load_kw)
            if not device.startswith("cuda"):
                model = model.to("cpu")
            break
        except Exception as exc:
            errors.append(f"{arch}: {exc}")

    if model is None:
        # Fallbacks
        from transformers import AutoModel, AutoModelForCausalLM

        for loader in (AutoModel, AutoModelForCausalLM):
            try:
                dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
                load_kw = {**kwargs, "torch_dtype": dtype}
                if device.startswith("cuda"):
                    load_kw["device_map"] = "auto"
                model = loader.from_pretrained(model_ref, **load_kw)
                if not device.startswith("cuda"):
                    model = model.to("cpu")
                break
            except Exception as exc:
                errors.append(f"{loader.__name__}: {exc}")

    if model is None:
        raise RuntimeError("AutoModel load failed: " + " | ".join(errors[:3]))

    if not hasattr(processor, "apply_chat_template"):
        raise RuntimeError("processor has no apply_chat_template — skip auto chat path")

    def synthesize(runtime, text, out_wav, *, voice_id="default", language="Auto"):
        proc, mdl = runtime["processor"], runtime["model"]
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "Generate audio following instruction."}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            },
        ]
        # Some models also accept a scene role — try with, then without
        try:
            inputs = proc.apply_chat_template(
                [
                    conversation[0],
                    {
                        "role": "scene",
                        "content": [{"type": "text", "text": "Audio is recorded from a quiet room."}],
                    },
                    conversation[1],
                ],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                sampling_rate=24000,
                return_tensors="pt",
            )
        except Exception:
            inputs = proc.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        model_device = next(mdl.parameters()).device
        if isinstance(inputs, dict):
            inputs = {
                k: (v.to(model_device) if hasattr(v, "to") else v)
                for k, v in inputs.items()
            }
            outputs = mdl.generate(**inputs, max_new_tokens=1024, do_sample=False)
        else:
            outputs = mdl.generate(
                inputs.to(model_device), max_new_tokens=1024, do_sample=False
            )

        if hasattr(proc, "batch_decode") and hasattr(proc, "save_audio"):
            decoded = proc.batch_decode(outputs)
            proc.save_audio(decoded, out_wav)
        else:
            raise RuntimeError("processor cannot save_audio after generate")

        if not os.path.isfile(out_wav):
            alt = out_wav.replace(".wav", "_0.wav")
            if os.path.isfile(alt):
                os.replace(alt, out_wav)
        import soundfile as sf

        _data, sr = sf.read(out_wav)
        return int(sr)

    return {
        "kind": "auto_transformers",
        "runtime": {"processor": processor, "model": model},
        "synthesize": synthesize,
    }


# ---------------------------------------------------------------------------
# LLM recipe generation
# ---------------------------------------------------------------------------

RECIPE_SYSTEM = """You are an expert at wiring Hugging Face models into a tiny text-to-speech adapter.
Return ONLY one ```python code block.

The module MUST define:
  PIP_PACKAGES: list[str]   # real PyPI names only, e.g. ["speechbrain"] — never requirements.txt or "."
                            # a "git+https://github.com/org/repo.git" entry is allowed and is the
                            # right choice when the PyPI name is a stub or the repo is unreleased
  PYTHON_VERSION: str       # optional, e.g. "3.11" — ONLY when the library genuinely requires
                            # a different Python. Omit it otherwise: setting it forces a slow
                            # rebuild of the environment from scratch.
  def load(hf_model_id: str, device: str):
      \"\"\"Return opaque runtime.\"\"\"
  def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default", language: str = "Auto") -> int:
      \"\"\"Turn TEXT into speech, write WAV to out_wav, return sample_rate.\"\"\"

Rules:
- Prefer the README section that does full text→speech (not vocoder-only spectrogram→wav).
- If this Hub repo is a vocoder only (HiFiGAN etc.), pair it with the TTS model shown in the README
  (e.g. Tacotron2 + HiFiGAN) so synthesize(text) still works end-to-end.
- Look at the `files:` list — never assume standard filenames like model.safetensors.
  If the weights/config have custom names, hf_hub_download those exact files and use the
  library's from-local loader (e.g. Model.from_local(config_path, weights_path)) instead of
  from_pretrained(repo_id).
- On Windows, NEVER wrap hf_model_id with pathlib.Path before from_pretrained —
  Path("org/model") becomes "org\\model" and Hub rejects it. Prefer:
    from huggingface_hub import snapshot_download
    local = snapshot_download(hf_model_id)
    Model.from_pretrained(local, trust_remote_code=True, ...)
  Or pass hf_model_id as a plain str (the caller may already pass a local snapshot path).
- NEVER call bare eval()/exec()/compile(). model.eval() is fine.
- NEVER import subprocess/ctypes/socket.
- Put every third-party import's package in PIP_PACKAGES.
- Write the WAV with soundfile (sf.write) or scipy.io.wavfile.write. Avoid
  torchaudio.save — recent versions route through TorchCodec and fail without it.
  Move tensors to CPU float32 numpy first.
- Keep it short and robust.
"""


def ask_llm_for_recipe(
    hf_model_id: str,
    hub_ctx: dict,
    errors: str,
    *,
    feedback: str = "",
) -> str:
    from llm_client import get_llm_client

    client = get_llm_client()
    blocks = hub_ctx.get("code_blocks") or []
    block_txt = "\n\n---\n\n".join(blocks[:5])[:10000]
    user = (
        f"HF model id: {hf_model_id}\n"
        f"library_name: {hub_ctx.get('library_name')}\n"
        f"model_type: {hub_ctx.get('config_model_type')}\n"
        f"architectures: {hub_ctx.get('architectures')}\n"
        f"pipeline_tag: {hub_ctx.get('pipeline_tag')}\n"
        f"tags: {(hub_ctx.get('tags') or [])[:25]}\n"
        f"pip_hints_from_readme: {hub_ctx.get('pip_hints')}\n"
        f"files: {(hub_ctx.get('siblings') or [])[:30]}\n"
        f"Prior automated probe errors:\n{errors[:2500]}\n"
    )
    if feedback:
        user += f"\nLast recipe failed with:\n{feedback[:2500]}\nFix the recipe. "
        user += "If ImportError, ensure PIP_PACKAGES includes that package.\n"
    user += f"\nREADME excerpt:\n{(hub_ctx.get('readme') or '')[:7000]}\n"
    if block_txt:
        user += f"\nREADME python blocks:\n{block_txt}\n"
    raw = client.complete(RECIPE_SYSTEM, user)
    return _extract_code_block(raw)


# Names worth showing the recipe writer. A TTS package exports hundreds of
# symbols and the prompt has a budget; these are the ones a `load` or
# `synthesize` is ever built out of.
_API_MARKERS = (
    "tts", "speech", "audio", "voice", "vocoder", "codec",
    "model", "processor", "tokenizer", "pipeline", "inference",
    "generat", "synth", "load", "infer",
)

# Read, never imported. Importing a TTS package's submodules pulls in torch and
# a codec per module and took over three minutes on `moshi` before timing out;
# parsing them takes under a second, cannot execute a side effect, and reports
# the modules that fail to import too — which are exactly the ones a generator
# most needs to be steered away from.
_API_PROBE = r'''
import ast, importlib.util, json, sys
from pathlib import Path

MARKERS = %(markers)r
LIMIT_PER_MODULE = 30
MAX_FILES = 400
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
found = {}

def interesting(name):
    if name.startswith("_"):
        return False
    lowered = name.lower()
    return any(marker in lowered for marker in MARKERS)

for package_name in %(packages)r:
    try:
        spec = importlib.util.find_spec(package_name)
    except Exception as exc:
        spec = None
    if spec is None:
        found[package_name] = ["<not installed>"]
        continue

    files = []
    if spec.origin and spec.origin.endswith(".py"):
        files.append((package_name, Path(spec.origin)))
    for root in list(spec.submodule_search_locations or []):
        for path in sorted(Path(root).rglob("*.py")):
            parts = list(path.relative_to(root).with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts.pop()
            if len(parts) > 3 or any(p.startswith((".", "_")) for p in parts):
                continue        # private and vendored subtrees are not the API
            files.append((".".join([package_name] + parts), path))

    for module_name, path in files[:MAX_FILES]:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        names = sorted({
            node.name for node in tree.body
            if isinstance(node, DEFINITIONS) and interesting(node.name)
        })
        if names:
            found[module_name] = names[:LIMIT_PER_MODULE]

json.dump(found, sys.stdout)
'''


# Packages every recipe declares and none of them is confused about. Walking
# `transformers` alone imports several thousand submodules and buries the one
# package the recipe actually got wrong.
_API_UNINTERESTING = frozenset({
    "torch", "torchaudio", "torchvision", "transformers", "numpy", "scipy",
    "soundfile", "librosa", "accelerate", "huggingface_hub", "datasets",
    "einops", "tqdm", "safetensors", "sentencepiece", "protobuf",
})


def _import_error_package(exc: BaseException) -> str:
    """The package an `ImportError: cannot import name 'X' from 'pkg'` blames."""
    match = re.search(
        r"cannot import name\s+'[^']+'\s+from\s+'([\w.]+)'", str(exc)
    )
    if match:
        return match.group(1).split(".")[0]
    name = getattr(exc, "name", "") or ""
    return str(name).split(".")[0]


def _installed_top_levels(source: str) -> list[str]:
    """Top-level import names a recipe's PIP_PACKAGES plausibly provide."""
    names: list[str] = []
    for spec in _recipe_directive(source, "PIP_PACKAGES") or []:
        bare = re.split(r"[<>=!\[; ]", str(spec).strip())[0]
        if bare.startswith("git+"):
            bare = bare.rstrip("/").rsplit("/", 1)[-1]
            bare = re.sub(r"\.git$|@.*$", "", bare)
        bare = bare.replace("-", "_").strip()
        if bare and bare not in names and bare not in _API_UNINTERESTING:
            names.append(bare)
    return names


def _package_api_digest(
    packages: list[str],
    python_exe: Optional[str] = None,
    *,
    extra_path: str = "",
) -> str:
    """What these packages actually export, read out of the environment.

    Every recipe tier can install the right package and still fail, because the
    generator has read a README and not the source: `VibeVoiceForConditional-
    Generation` instead of `...GenerationInference`, `MoshiModel` where there is
    no such class, `Qwen3TTSForConditionalGeneration` from a package that
    exports none of it. Four of the first fifteen models in the catalog failed
    that exact way, and retrying only produced a fresh guess, because the
    feedback said the name was wrong without ever saying what the names are.

    So the environment is asked. The digest is truncated hard: it is a hint for
    the next attempt, not documentation, and a prompt full of symbol names
    crowds out the README that explains how to use them.
    """
    if not packages:
        return ""
    script = _API_PROBE % {"markers": _API_MARKERS, "packages": packages}
    executable = python_exe or sys.executable
    environment = os.environ.copy()
    if extra_path:
        environment["PYTHONPATH"] = os.pathsep.join(
            [extra_path, environment.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
    try:
        done = subprocess.run(
            [executable, "-c", script], capture_output=True, text=True,
            timeout=120, preexec_fn=_die_with_parent, env=environment,
        )
        api = json.loads(done.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"  [hf_tts] could not introspect {packages}: {exc}")
        return ""
    if not api:
        return ""
    lines = [f"{module}: {', '.join(names)}" for module, names in sorted(api.items())]
    return "\n".join(lines)[:4000]


def _run_recipe_once(hf_model_id: str, source: str, device: str) -> dict:
    """Load recipe, heal environment errors, probe synth, return resolved backend dict."""
    ns = load_recipe_module(hf_model_id, source)
    load_id = materialize_for_load(hf_model_id)
    try:
        runtime = ns["load"](load_id, device)
    except Exception as exc:
        if try_heal_runtime_error(exc):
            runtime = ns["load"](load_id, device)
        else:
            raise

    def _synth(rt, text, out_wav, *, voice_id="default", language="Auto"):
        try:
            return ns["synthesize"](
                rt, text, out_wav, voice_id=voice_id, language=language
            )
        except Exception as exc:
            if try_heal_runtime_error(exc):
                return ns["synthesize"](
                    rt, text, out_wav, voice_id=voice_id, language=language
                )
            raise

    probe_synthesize(_synth, runtime, label="llm_recipe")
    return {
        "kind": "llm_recipe",
        "runtime": runtime,
        "synthesize": _synth,
        "ns": ns,
    }


def free_accelerator_memory() -> None:
    """Drop GPU allocations left behind by a failed attempt.

    Each failed recipe leaves a multi-GB model in the CUDA caching allocator; on
    a 6 GB card four retries exhaust the device before the LLM ever gets a fair
    shot at the model.
    """
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _recipe_directive(source: str, name: str) -> Any:
    """Read a module-level literal (PIP_PACKAGES, PYTHON_VERSION) without executing.

    Annotated assignments count. `SOURCE_CLONES: list[str] = []` is an
    `ast.AnnAssign`, not an `ast.Assign`, and reading only the latter meant a
    recipe that annotated the directive was silently handed *every* checkout
    under `.cache/git_src` — including `flash-attention`, whose unbuilt
    `flash_attn` package makes `transformers` believe FlashAttention 2 is
    installed and then die importing `flash_attn_2_cuda`. Silent, because the
    difference between "declared empty" and "not declared" is exactly the
    difference between an empty list and None here.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        elif isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        else:
            continue
        if value is None:  # a bare `NAME: type` annotation declares nothing
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                try:
                    return ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    return None
    return None


def _clone_unpackaged_sources(packages: list[str]) -> Optional[list[str]]:
    """Clone the git specs in `packages`; return what to install instead.

    The replacement list is the non-git packages plus whatever each clone's own
    `requirements.txt` asks for — a repo that cannot be pip-installed still
    knows its dependencies, and they are the reason a bare clone would fail to
    import a moment later. Returns None, distinct from an empty list, when
    nothing could be cloned: an unpackaged repo with no requirements legitimately
    leaves nothing to install, and the caller must not read that as failure.
    """
    replacement = [p for p in packages if not p.startswith("git+")]
    cloned = 0
    for spec in packages:
        if not spec.startswith("git+"):
            continue
        dest = clone_source_repo(spec, reason="not pip-installable")
        if dest is None:
            continue
        cloned += 1
        for pkg in _declared_requirements(dest):
            if pkg not in replacement:
                replacement.append(pkg)
    return replacement if cloned else None


def _declared_requirements(clone: Path) -> list[str]:
    """A source clone's `requirements.txt`, sanitised. Empty if it has none."""
    path = clone / "requirements.txt"
    if not path.is_file():
        return []
    declared = [
        line.strip()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        # `-r other.txt` and `--extra-index-url` are directives, not packages,
        # and passing them through as names is how a resolver ends up trying to
        # install a file path.
        if line.strip() and not line.lstrip().startswith(("#", "-"))
    ]
    return _sanitize_pip_specs(declared)


def heal_isolated_missing_module(
    exc: BaseException, hub_ctx: dict, hf_model_id: str = ""
) -> bool:
    """Clone a README's git repo so an isolated worker can import from it.

    `try_heal_runtime_error` is the in-process version of this and cannot be
    used here: it repairs *this* interpreter, and the recipe runs in another
    one. The common shape is a PyPI name that exists but is not the project —
    `pip install cosyvoice` succeeds and provides no `cosyvoice.cli` — so the
    install looks clean and the failure only shows up at import.

    Returns True if a clone now provides the missing top-level package, in which
    case `source_clone_dirs()` puts it on the next worker's path and the same
    recipe source is worth retrying unchanged.
    """
    missing = _missing_module_from_exc(exc)
    if not missing:
        return False
    root = missing.split(".")[0]
    for url in hub_ctx.get("github_urls") or []:
        dest = clone_source_repo(url, reason=f"{root!r} missing in isolated env")
        if dest is None:
            continue
        for parent in (dest, dest / "src"):
            if not ((parent / root).is_dir() or (parent / f"{root}.py").is_file()):
                continue
            print(f"  [hf_tts] {root!r} found in source clone {parent}")
            # An unpackaged clone brings none of its dependencies with it, and
            # the next import failure would be one of them.
            requirements = _declared_requirements(dest)
            if requirements and hf_model_id:
                import tts_env

                try:
                    tts_env.install(hf_model_id, requirements)
                except Exception as install_exc:
                    print(f"  [hf_tts] clone requirements soft-fail: {install_exc}")
            return True
    return False


def _run_recipe_isolated(hf_model_id: str, source: str, device: str) -> dict:
    """Run the recipe inside its own venv so its deps can't fight the main one."""
    import tts_env

    packages = _sanitize_pip_specs(list(_recipe_directive(source, "PIP_PACKAGES") or []))
    py_version = _recipe_directive(source, "PYTHON_VERSION")
    # None means "every clone", which is the only safe default for a recipe the
    # LLM wrote. See `source_clone_dirs`.
    clone_filter = _recipe_directive(source, "SOURCE_CLONES")
    for pkg in packages:
        blocker = _platform_blocker(pkg)
        if blocker:
            raise UnsupportedPlatformError(f"{pkg!r} is unavailable here: {blocker}")

    version = str(py_version) if py_version else None
    try:
        tts_env.ensure_env(hf_model_id, python_version=version, packages=packages)
    except tts_env.EnvError:
        # Nothing installed. Usually one unpackaged git repo: Step-Audio and
        # GLM-TTS are directories of modules with a requirements.txt and no
        # pyproject.toml, so `pip install git+…` can only ever fail on them.
        # Cloning puts them on the worker's path and installs what they declare
        # instead, which is the same thing their own READMEs tell a human to do.
        rescued = _clone_unpackaged_sources(packages)
        if rescued is None:
            raise
        tts_env.ensure_env(hf_model_id, python_version=version, packages=rescued)

    path = write_recipe(hf_model_id, source)

    def _synth(rt, text, out_wav, *, voice_id="default", language="Auto"):
        return rt.synthesize(text, out_wav, voice_id=voice_id, language=language)

    def _synth_batch(rt, texts, out_wavs, *, voice_ids=None, languages=None):
        return rt.synthesize_batch(
            texts, out_wavs, voice_ids=voice_ids, languages=languages
        )

    load_id = materialize_for_load(hf_model_id)

    def _attempt(dev: str) -> dict:
        # Source clones (for repos whose wheels are broken) live outside the venv.
        worker = tts_env.RecipeWorker(
            hf_model_id,
            path,
            dev,
            load_model_id=load_id,
            extra_paths=source_clone_dirs(clone_filter),
        )
        try:
            worker.load()
            probe_synthesize(_synth, worker, label=f"isolated_recipe[{dev}]")
        except Exception:
            worker.close()
            raise
        resolved = {
            "kind": "isolated_recipe",
            "runtime": worker,
            "synthesize": _synth,
            "close": worker.close,
        }
        # Advertised only when the recipe really implements it. The probe above
        # deliberately stays single-shot: it is the "does this model work at
        # all" gate, and failing a model because its batch path is broken would
        # lose audio the single path could still produce. The caller falls back
        # per batch anyway.
        if getattr(worker, "supports_batch", False):
            resolved["synthesize_batch"] = _synth_batch
            resolved["max_batch"] = worker.max_batch
            print(f"  [hf_tts] {hf_model_id} recipe implements synthesize_batch "
                  f"(max_batch={worker.max_batch or 'unset'})")
        return resolved

    try:
        return _attempt(device)
    except Exception as exc:
        blob = " ".join(str(a) for a in getattr(exc, "args", ()) if a)
        cuda_missing = "not compiled with cuda" in blob.lower() or (
            "cuda" in blob.lower() and "no cuda" in blob.lower()
        )
        if not cuda_missing or device == "cpu":
            raise
        print("  [hf_tts] env torch has no CUDA; retrying isolated recipe on CPU")
        return _attempt("cpu")


def _llm_recipe_runtime(
    hf_model_id: str,
    hub_ctx: dict,
    errors: str,
    device: str,
    *,
    isolated: bool = False,
    seed_sources: Optional[list[str]] = None,
):
    if not llm_solve_enabled():
        raise RuntimeError("AUTO_TTS_LLM_SOLVE=0 and no generic backend worked")

    # Lazy import: see the matching import in resolve_tts_backend for why this
    # isn't a module-level import.
    from worker import JobTimeoutError

    feedback = ""
    last_error = "no attempt ran"
    run_recipe = _run_recipe_isolated if isolated else _run_recipe_once
    # Recipes written during the in-process pass are worth re-trying in a clean
    # env before spending another LLM call on them.
    pending = list(seed_sources or [])
    produced = _LAST_RECIPE_SOURCES.setdefault(hf_model_id, [])

    register_git_hints(list(hub_ctx.get("github_urls") or []))
    hints = _sanitize_pip_specs(list(hub_ctx.get("pip_hints") or []))
    if hints and auto_install_enabled() and not isolated:
        try:
            ensure_pip(hints)
        except Exception as exc:
            print(f"  [hf_tts] pip_hints install soft-fail: {exc}")

    total = llm_retries() + len(pending)
    for attempt in range(1, total + 1):
        # The previous except block has exited by now, so the failed attempt's
        # frames (and the model they pinned) are collectable.
        free_accelerator_memory()
        label = "cached-source" if pending else "LLM"
        print(f"  [hf_tts] {label} recipe attempt {attempt}/{total}"
              f"{' (isolated env)' if isolated else ''}")
        try:
            if pending:
                source = pending.pop(0)
            else:
                source = ask_llm_for_recipe(
                    hf_model_id, hub_ctx, errors, feedback=feedback
                )
                if hints and "PIP_PACKAGES" not in source:
                    source = f"PIP_PACKAGES = {hints!r}\n" + source
                produced.append(source)

            # Up to 2 install-heal retries on the same recipe source
            heal_exc: Optional[Exception] = None
            for heal in range(3):
                try:
                    resolved = run_recipe(hf_model_id, source, device)
                    print(f"  [hf_tts] recipe cached -> {recipe_path(hf_model_id)}")
                    return resolved
                except (UnsupportedPlatformError, HubAccessError):
                    raise
                except Exception as exc:
                    raise_if_hub_access_error(exc, hf_model_id)
                    heal_exc = exc
                    healed = (
                        heal_isolated_missing_module(exc, hub_ctx, hf_model_id)
                        if isolated
                        else try_heal_runtime_error(exc)
                    )
                    if heal < 2 and healed:
                        print(f"  [hf_tts] retrying recipe after heal {heal + 1}")
                        continue
                    break
            raise heal_exc or RuntimeError("recipe failed")
        except (UnsupportedPlatformError, HubAccessError, JobTimeoutError):
            raise
        except Exception as exc:
            raise_if_hub_access_error(exc, hf_model_id)
            feedback = traceback.format_exc()[-2000:]
            msg = " ".join(str(a) for a in exc.args if a) or repr(exc)
            last_error = f"[{type(exc).__name__}] {msg}"
            # Drop every frame reference before the next attempt loads a model.
            heal_exc = None
            _forget_traceback(exc)
            if "Entry Not Found" in msg or "404" in msg:
                feedback += (
                    f"\nNOTE: that filename does not exist in the repo. The repo's actual "
                    f"files are: {hub_ctx.get('siblings')}. hf_hub_download the exact "
                    f"weights/config filenames and load from local paths."
                )
            missing = _missing_module_from_exc(exc)
            if missing:
                feedback += (
                    f"\nNOTE: pip package named {missing!r} does NOT provide the "
                    f"{missing!r} module (PyPI stub). Use the git install from the "
                    f"README instead, e.g. PIP_PACKAGES=['git+https://github.com/...'] "
                    f"— candidates: {hub_ctx.get('github_urls')}"
                )
            elif isinstance(exc, (ImportError, AttributeError)):
                # The package installed and the name was wrong. Guessing again
                # from the same README produces another wrong name; the symbol
                # table does not.
                import tts_env

                # The exception names the package it could not find the symbol
                # in; the declared packages are the fallback for an
                # AttributeError, which names nothing useful.
                blamed = _import_error_package(exc)
                packages = (
                    [blamed] if blamed and blamed not in _API_UNINTERESTING
                    else _installed_top_levels(source)
                )
                digest = _package_api_digest(
                    packages,
                    str(tts_env.env_python(hf_model_id)) if isolated else None,
                )
                if digest:
                    feedback += (
                        "\nNOTE: the package IS installed; the name you imported does "
                        "not exist in it. These are the symbols it actually defines — "
                        "import only from this list:\n" + digest
                    )
            print(
                f"  [hf_tts] recipe attempt {attempt} failed "
                f"[{type(exc).__name__}]: {msg[:400]}"
            )
            # Only ever the draft this attempt wrote. `write_recipe` diverts a
            # generated recipe away from a curated slug, so on a curated model
            # the file at `recipe_path` is the reviewed one and deleting it here
            # would throw away work to clean up after a failure that is not its.
            try:
                doomed = (
                    generated_recipe_path(hf_model_id)
                    if is_curated_recipe(hf_model_id)
                    else recipe_path(hf_model_id)
                )
                doomed.unlink(missing_ok=True)
            except Exception:
                pass
    raise RuntimeError(f"auto-solve failed after {total} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Public resolver
# ---------------------------------------------------------------------------

def resolve_tts_backend(hf_model_id: str) -> dict:
    """Return {synthesize, runtime, kind} that can produce WAVs for this Hub id."""
    # Lazy import: worker.py already imports from this module lazily (inside a
    # function body) for the same reason — a module-level import either way
    # would make worker.py and hf_tts_solver.py circularly depend on each other.
    from worker import JobTimeoutError

    hf_model_id = normalize_hf_repo_id(hf_model_id)
    with _LOCK:
        if hf_model_id in _SOLVE_FAIL:
            raise RuntimeError(_SOLVE_FAIL[hf_model_id])
        if hf_model_id in _RESOLVED:
            return _RESOLVED[hf_model_id]

    device = _pick_device()
    prime_source_clones()
    ensure_torch_compile_safe()
    ensure_espeak_ready()

    # A curated recipe can declare `NOT_ON_HUB = True` when its weights come
    # from somewhere else (a GitHub release, say) and the id is only a name.
    # The Hub answers 401 for an id that does not exist, which the access probe
    # below cannot tell from a gated repo, so it would quarantine the model.
    not_on_hub = False
    try:
        not_on_hub = "NOT_ON_HUB = True" in recipe_path(hf_model_id).read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        pass

    # Gated / unauthorized repos cannot be fixed by pip or LLM recipes.
    if not not_on_hub:
        try:
            assert_hub_download_access(hf_model_id)
        except HubAccessError as exc:
            _quarantine(hf_model_id, str(exc), exc)

    hub_ctx = {} if not_on_hub else fetch_hub_context(hf_model_id)
    register_git_hints(list(hub_ctx.get("github_urls") or []))
    errors: list[str] = []

    # 1) Cached recipe that still probes
    #
    # A recipe may declare `ISOLATED_ENV = True`, and then it is never tried in
    # process. Without that escape hatch a curated recipe for a model with
    # incompatible dependencies is not merely useless but self-destructive:
    # `load_recipe_module` installs `PIP_PACKAGES` into the shared venv, the
    # constraints file correctly refuses to downgrade transformers for it, and
    # `try_load_cached_recipe` reads the resulting exception as "generated recipe
    # gone stale" and deletes the file. The hand-written recipe is then
    # regenerated by the LLM — worse — on every single run.
    cached_source = _cached_recipe_source(hf_model_id)
    needs_own_env = bool(
        cached_source and _recipe_directive(cached_source, "ISOLATED_ENV")
    )
    if needs_own_env:
        try:
            print(f"  [hf_tts] cached recipe for {hf_model_id} declares ISOLATED_ENV")
            resolved = _run_recipe_isolated(hf_model_id, cached_source, device)
            with _LOCK:
                _cache_resolved(hf_model_id, resolved)
            _stamp_architecture_family_from_resolve(hf_model_id, hub_ctx)
            return resolved
        except (UnsupportedPlatformError, HubAccessError, JobTimeoutError) as exc:
            _quarantine(hf_model_id, str(exc), exc)
        except Exception as exc:
            if is_hub_access_error(exc):
                _quarantine(hf_model_id, hub_access_message(hf_model_id, exc), exc)
            errors.append(f"cached_recipe_isolated: {exc}")
            print(f"  [hf_tts] isolated cached recipe failed: {exc}")

    cached = None if needs_own_env else try_load_cached_recipe(hf_model_id)
    if cached is not None:
        try:
            load_id = materialize_for_load(hf_model_id)
            runtime = cached["load"](load_id, device)

            def _synth(rt, text, out_wav, *, voice_id="default", language="Auto"):
                return cached["synthesize"](
                    rt, text, out_wav, voice_id=voice_id, language=language
                )

            probe_synthesize(_synth, runtime, label="cached_recipe")
            resolved = {"kind": "cached_recipe", "runtime": runtime, "synthesize": _synth}
            # See `_run_recipe_isolated` for why the probe stays single-shot.
            if callable(cached.get("synthesize_batch")):
                resolved["synthesize_batch"] = cached["synthesize_batch"]
                resolved["max_batch"] = int(cached.get("MAX_BATCH") or 0)
                print(f"  [hf_tts] {hf_model_id} recipe implements "
                      f"synthesize_batch (max_batch="
                      f"{resolved['max_batch'] or 'unset'})")
            with _LOCK:
                _cache_resolved(hf_model_id, resolved)
            _stamp_architecture_family_from_resolve(hf_model_id, hub_ctx)
            return resolved
        # A job-level timeout must abort the whole resolve attempt, not just this
        # one strategy — letting it fall through to `except Exception` below would
        # silently swallow the timeout and move on to the next (also slow)
        # strategy, defeating the timeout entirely. Observed live: jobs ran 30-55
        # minutes past their supposed 20-minute cap this way.
        except (UnsupportedPlatformError, HubAccessError, JobTimeoutError) as exc:
            _quarantine(hf_model_id, str(exc), exc)
        except Exception as exc:
            if is_hub_access_error(exc):
                _quarantine(hf_model_id, hub_access_message(hf_model_id, exc), exc)
            errors.append(f"cached_recipe: {exc}")
            print(f"  [hf_tts] cached recipe probe failed: {exc}")

    # 2) transformers pipeline
    try:
        print(f"  [hf_tts] trying transformers pipeline for {hf_model_id}")
        resolved = _pipeline_runtime(hf_model_id, device)
        probe_synthesize(resolved["synthesize"], resolved["runtime"], label="pipeline")
        with _LOCK:
            _cache_resolved(hf_model_id, resolved)
        _stamp_architecture_family_from_resolve(hf_model_id, hub_ctx)
        return resolved
    except (UnsupportedPlatformError, HubAccessError, JobTimeoutError) as exc:
        _quarantine(hf_model_id, str(exc), exc)
    except Exception as exc:
        if is_hub_access_error(exc):
            _quarantine(hf_model_id, hub_access_message(hf_model_id, exc), exc)
        errors.append(f"pipeline: {exc}")
        print(f"  [hf_tts] pipeline failed: {exc}")

    # 3) generic AutoProcessor / AutoModel chat-audio path
    try:
        print(f"  [hf_tts] trying generic Auto* chat/audio path for {hf_model_id}")
        resolved = _auto_model_runtime(hf_model_id, device, hub_ctx)
        probe_synthesize(resolved["synthesize"], resolved["runtime"], label="auto_transformers")
        # Persist as a thin recipe so next cold start skips probes
        _write_passthrough_marker(hf_model_id, "auto_transformers")
        with _LOCK:
            _cache_resolved(hf_model_id, resolved)
        _stamp_architecture_family_from_resolve(hf_model_id, hub_ctx)
        return resolved
    except (UnsupportedPlatformError, HubAccessError, JobTimeoutError) as exc:
        _quarantine(hf_model_id, str(exc), exc)
    except Exception as exc:
        if is_hub_access_error(exc):
            _quarantine(hf_model_id, hub_access_message(hf_model_id, exc), exc)
        errors.append(f"auto_transformers: {exc}")
        print(f"  [hf_tts] auto transformers path failed: {exc}")

    # 4) LLM writes + probes a custom recipe from Hub README
    try:
        print(f"  [hf_tts] auto-solving via Hub README + LLM for {hf_model_id}")
        resolved = _llm_recipe_runtime(
            hf_model_id, hub_ctx, "\n".join(errors), device
        )
        with _LOCK:
            _cache_resolved(hf_model_id, resolved)
        _stamp_architecture_family_from_resolve(hf_model_id, hub_ctx)
        return resolved
    except (UnsupportedPlatformError, HubAccessError, JobTimeoutError) as exc:
        _quarantine(hf_model_id, f"unsupported / no Hub access — {exc}", exc)
    except Exception as exc:
        errors.append(f"llm_recipe: {exc}")
        print(f"  [hf_tts] in-process recipes failed: {exc}")

    # 5) Same recipes, but in a dedicated venv (own Python version + deps)
    if not isolated_env_enabled():
        _quarantine(
            hf_model_id,
            "no backend worked and AUTO_TTS_ISOLATED_ENV=0",
            RuntimeError("; ".join(errors[-3:])),
        )
    try:
        print(f"  [hf_tts] retrying in an isolated env for {hf_model_id}")
        resolved = _llm_recipe_runtime(
            hf_model_id,
            hub_ctx,
            "\n".join(errors),
            device,
            isolated=True,
            seed_sources=_LAST_RECIPE_SOURCES.get(hf_model_id, [])[-2:],
        )
        with _LOCK:
            _cache_resolved(hf_model_id, resolved)
        _stamp_architecture_family_from_resolve(hf_model_id, hub_ctx)
        return resolved
    except (UnsupportedPlatformError, HubAccessError, JobTimeoutError) as exc:
        _quarantine(hf_model_id, f"unsupported / no Hub access — {exc}", exc)
    except Exception as exc:
        if is_hub_access_error(exc):
            _quarantine(hf_model_id, hub_access_message(hf_model_id, exc), exc)
        _quarantine(
            hf_model_id,
            "tried pipeline, Auto*, LLM recipes, and an isolated env. "
            f"Last error: {exc}",
            exc,
        )


def _quarantine(hf_model_id: str, reason: str, cause: BaseException) -> None:
    msg = f"Could not auto-wire {hf_model_id!r}. {reason}"
    # A transient cause (GPU OOM from sibling-worker contention, a job-level
    # timeout under load) must not permanently blacklist this model via
    # _SOLVE_FAIL — nothing clears that cache automatically (clear_solve_fail
    # is never called anywhere in this codebase except by an operator), so a
    # model that merely got unlucky once (GPU full when it tried to resolve)
    # would otherwise never get a genuine fresh attempt again, even long after
    # the contention clears. Observed live: resolve_tts_backend's line ~1643
    # short-circuit re-raises this cached message for every subsequent job
    # without ever actually retrying, silently burning that job's retry
    # budget on a doomed repeat instead of a real second chance. Reuses the
    # exact same classify_error worker.py already applies to job-level
    # failures, so "transient" means the same thing in both places. Lazy
    # import, matching resolve_tts_backend's own `from worker import
    # JobTimeoutError` above — worker.py -> hf_tts_adapter.py -> this module
    # is already a static import chain, so importing worker at module level
    # here would be circular.
    from worker import classify_error

    is_transient = False
    try:
        is_transient = classify_error(cause) == "transient"
    except Exception:
        pass
    if not is_transient:
        with _LOCK:
            _SOLVE_FAIL[hf_model_id] = msg
    raise RuntimeError(msg) from cause


def _write_passthrough_marker(hf_model_id: str, kind: str) -> None:
    meta_path(hf_model_id).write_text(
        json.dumps({"hf_model_id": hf_model_id, "resolved_kind": kind}, indent=2),
        encoding="utf-8",
    )


# Back-compat aliases used by older imports
def infer_builtin_backend(*_a, **_k) -> Optional[str]:
    return None


def solve_with_llm(hf_model_id: str, load_error: str) -> Any:
    resolved = resolve_tts_backend(hf_model_id)
    return resolved.get("ns") or resolved
