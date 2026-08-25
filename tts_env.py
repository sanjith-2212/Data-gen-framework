"""Per-model isolated Python environments for TTS recipes.

Hub TTS models want mutually incompatible dependency sets — transformers 4.x vs
5.x, numpy <2.3 vs >=2.5, a specific torch build, sometimes a specific Python
version. Installing all of them into one venv means every new model has a chance
of breaking the previous ones. This module gives each model its own uv-managed
venv, created with whatever Python version the recipe asks for, and runs the
recipe there in a subprocess.

uv hardlinks from a single global wheel cache, so N envs that share a torch
build cost roughly one torch on disk rather than N.

Classes:
    EnvError: Creating, populating, or driving an isolated environment failed.
    RecipeWorker: A recipe loaded in an isolated interpreter and kept warm
        across calls, so a model is loaded once rather than once per job. Talks
        newline-delimited JSON to `tts_env_worker.py` over stdin/stdout, with a
        reader thread so a hung child hits a timeout instead of blocking.

Global variables:
    _HERE: This file's directory; the default root for `.cache/envs`.
    WORKER_SCRIPT: Path to `tts_env_worker.py`, the child-side host process.
    _REQ_NAME: Matches a bare, unpinned requirement. Only those are candidates
        for reuse from the inherited environment — anything with a version
        specifier or a git URL must actually be installed.

Env:
  TTS_ENV_DIR=...            where venvs live (default .cache/envs)
  TTS_ENV_LOAD_TIMEOUT=1800  seconds to wait for a model to load
  TTS_ENV_SYNTH_TIMEOUT=900  seconds to wait for one synthesis
  AXORY_TORCH_INDEX_URL=...  index to pull a GPU-capable torch from when the
                             env's own torch has no kernels for this host
"""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

try:
    import fcntl  # POSIX only -- this is what actually runs in production
except ImportError:
    fcntl = None  # Windows dev machine: _model_env_lock becomes a documented no-op

_HERE = Path(__file__).resolve().parent

# Every RecipeWorker's child PID, tracked from spawn until close() completes.
# This is a belt-and-suspenders safety net, not the primary cleanup path:
# RecipeWorker.close() (called from every known failure handler in
# hf_tts_solver.py) is supposed to be sufficient on its own, but a live
# incident showed children surviving anyway — most likely a signal arriving
# in the narrow window between subprocess.Popen() succeeding and the caller's
# own try/except actually being entered, or an exception's retained traceback
# keeping the RecipeWorker object (and its live subprocess reference) alive
# past where garbage collection would otherwise let __del__ close it. Rather
# than chase every possible interrupt point across five call sites, this
# tracks every spawned child centrally so reap_orphaned_recipe_workers() can
# force-kill anything left over regardless of why close() didn't run.
_ACTIVE_PIDS: set[int] = set()
WORKER_SCRIPT = _HERE / "tts_env_worker.py"

_PR_SET_PDEATHSIG = 1  # linux/prctl.h

# Resolved at import time, in the parent, on purpose. `die_with_parent` runs
# after fork() and before exec(), where the only safe operations are
# async-signal-safe ones: if another thread held the import lock at the moment
# of the fork -- and this module spawns reader threads -- an `import` in the
# child deadlocks it forever. So the libc handle and the signal number are
# looked up here and merely *used* there.
try:
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:  # not Linux, or no glibc under that name
    _LIBC = None
_SIGKILL = int(signal.SIGKILL)


def die_with_parent() -> None:
    """`preexec_fn` asking the kernel to kill this child when its parent exits.

    Everything above is cleanup the parent has to be alive to perform, which is
    no help when the parent is what died. A `pkill` on a stuck solver once left
    its `pip install` running; the orphan finished four minutes later and wrote
    an older torch over the CUDA 13 build that had been reinstalled in the
    meantime, breaking every model in the shared venv from a process nobody
    knew was still there.

    `PR_SET_PDEATHSIG` closes that hole without anyone having to remember. The
    fork-to-prctl window is still racy -- the parent can already be gone before
    the request is registered, and then no signal ever comes -- so the parent
    is re-checked immediately afterwards.
    """
    if _LIBC is None:
        return  # unsupported platform: the child is merely unsupervised
    original = os.getppid()
    _LIBC.prctl(_PR_SET_PDEATHSIG, _SIGKILL)
    if os.getppid() != original:
        os._exit(1)


def _kill_tree(pid: int, sig: int) -> None:
    """Signal `pid` and everything it spawned, when that can be done safely.

    Workers are started with `start_new_session=True`, so a healthy one is the
    leader of a process group containing all of its descendants and nothing
    else — which is what makes `killpg` the right tool and also what makes it
    dangerous: if the group id is *not* the pid, the group is somebody else's,
    quite possibly this process's own, and signalling it would take the whole
    pipeline down. So the leadership is verified first and the call degrades to
    a plain per-process kill when it cannot be.
    """
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
            return
    except (OSError, AttributeError):
        pass
    try:
        os.kill(pid, sig)
    except OSError:
        pass


class EnvError(RuntimeError):
    """Creating or driving an isolated environment failed."""


def current_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def env_root() -> Path:
    root = Path(os.getenv("TTS_ENV_DIR") or (_HERE / ".cache" / "envs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", (model_id or "").strip())[:100]


def env_dir(model_id: str) -> Path:
    return env_root() / _slug(model_id)


@contextlib.contextmanager
def _model_env_lock(model_id: str):
    """Cross-PROCESS lock (not just cross-thread) serializing venv creation
    and installs for one model. Two pipeline worker processes on the same
    machine (WORKERS_PER_CELL>1) can both be handed a job for the very same
    brand-new model before either has built its venv — without this,
    `ensure_env`'s `shutil.rmtree(d, ...)` + `uv venv ... --clear` could run
    twice concurrently against the identical directory `d`, and `install`'s
    `uv pip install` likewise, risking a genuinely corrupted or half-installed
    venv rather than just wasted duplicate work. The lock file lives next to
    (not inside) the venv directory, so ensure_env's own rmtree of `d` never
    touches it. No-op (documented, not silently pretending to be safe) on
    Windows, where fcntl doesn't exist — this codebase's actual deployment
    target is Linux, matching the SIGALRM/SIGKILL platform-guard pattern used
    elsewhere.
    """
    if fcntl is None:
        yield
        return
    lock_path = env_root() / f"{_slug(model_id)}.lock"
    fh = open(lock_path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def env_python(model_id: str) -> Path:
    d = env_dir(model_id)
    return d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _uv() -> list[str]:
    """uv as a module beats a PATH lookup — it is a dependency of this repo."""
    try:
        subprocess.check_output(
            [sys.executable, "-m", "uv", "--version"], stderr=subprocess.STDOUT
        )
        return [sys.executable, "-m", "uv"]
    except Exception:
        if shutil.which("uv"):
            return ["uv"]
        raise EnvError("uv is not installed; pip install uv")


def _timeout(name: str, default: int) -> int:
    try:
        return max(30, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _state_file(model_id: str) -> Path:
    return env_dir(model_id) / ".tts_env.json"


def _read_state(model_id: str) -> dict:
    try:
        return json.loads(_state_file(model_id).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_state(model_id: str, state: dict) -> None:
    try:
        _state_file(model_id).write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def _interpreter_works(py: Path) -> bool:
    """A leftover python.exe is not proof of a usable venv."""
    if not py.exists():
        return False
    try:
        return subprocess.call(
            [str(py), "-c", "import sys, encodings"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) == 0
    except Exception:
        return False


# Seeded into every freshly created venv, before the model's own requirements.
#
# A `uv venv` is bare — no setuptools, no pip — which is right for an
# application and wrong for a research TTS package. Five of the catalog's
# models failed resolve on `No module named 'pkg_resources'`, `'requests'` or
# `'huggingface_hub'`: dependencies so ubiquitous that their own authors
# stopped declaring them, and which are present in every environment those
# authors ever tested in. Seeding them costs a few megabytes shared across all
# the envs via uv's hardlink cache, and turns five silent losses into five
# models that at least get as far as their real problem.
BASELINE_PACKAGES: tuple[str, ...] = (
    "setuptools", "wheel", "packaging", "requests", "huggingface_hub",
)


def _inherits_system_packages(d: Path) -> bool:
    """True if this venv still has the host's site-packages on its path.

    Envs used to be created with `--system-site-packages`, on the theory that an
    env built against the same interpreter version would inherit the heavy
    shared wheels and cost megabytes instead of gigabytes. It never did. `uv
    venv --python 3.12` bases the env on `/usr/bin/python3.12`, so "system" here
    means Ubuntu's `/usr/lib/python3/dist-packages` — 193 apt packages, no
    torch — and not this project's `.venv`, which is where the heavy wheels
    actually live and which is never on the path. Every model env downloaded its
    own torch regardless.

    What the flag did deliver was contamination, in both directions. `install()`
    skips anything already importable, so a host package satisfied a
    requirement and the real wheel was never installed: that is why the logs
    read "reusing existing setuptools wheel packaging requests". And vLLM's
    model-registry inspection died importing `botocore` from dist-packages,
    which pulled the host's `pyOpenSSL` against the venv's much newer
    `cryptography` and raised `module 'lib' has no attribute 'GEN_EMAIL'` —
    reported upstream only as "Model architectures ['Step1ForCausalLM'] failed
    to be inspected".

    Treating an inherited env as stale rebuilds it. That is not free, but the
    alternative — flipping the flag in place — would leave every requirement the
    host had silently satisfied recorded as installed and actually absent.
    """
    cfg = d / "pyvenv.cfg"
    try:
        text = cfg.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "include-system-site-packages":
            return value.strip().lower() == "true"
    return False


def ensure_env(
    model_id: str,
    *,
    python_version: Optional[str] = None,
    packages: Optional[list[str]] = None,
    rebuild: bool = False,
) -> Path:
    """Create (or reuse) the venv for this model and return its interpreter."""
    want = (python_version or current_python_version()).strip()
    d = env_dir(model_id)
    py = env_python(model_id)

    # Two worker processes on the same machine (WORKERS_PER_CELL>1) can each be
    # handed a job for the same brand-new model before either has built its
    # venv — without serializing here, two concurrent `uv venv ... --clear` /
    # `uv pip install` runs against the identical directory `d` risk a
    # genuinely corrupted or half-installed venv, not just wasted duplicate
    # work. install() is only ever called from within this function (the sole
    # call site, checked directly), so holding the lock for this whole body —
    # including the install() call at the end — cannot self-deadlock.
    with _model_env_lock(model_id):
        state = _read_state(model_id)

        stale = rebuild or (
            state.get("python_version") and state["python_version"] != want
        ) or _inherits_system_packages(d)
        if stale or not _interpreter_works(py):
            # --clear handles the common Windows case where a previous rmtree left a
            # locked python.exe behind: without it uv refuses the existing directory.
            shutil.rmtree(d, ignore_errors=True)
            args = [*_uv(), "venv", str(d), "--python", want, "--clear"]
            print(f"  [tts_env] creating venv for {model_id} (python {want})")
            try:
                subprocess.check_call(
                    args, stdout=sys.stderr, stderr=sys.stderr,
                    preexec_fn=die_with_parent,
                )
            except subprocess.CalledProcessError as exc:
                raise EnvError(f"uv venv failed for python {want}: {exc}") from exc
            state = {"python_version": want, "installed": []}

        if not _interpreter_works(py):
            raise EnvError(f"venv created but interpreter is unusable at {py}")

        state.setdefault("python_version", want)
        state.setdefault("installed", [])
        _write_state(model_id, state)

        # Unconditional rather than only on creation, so the envs built before
        # this existed are repaired too. `install` skips anything already
        # recorded or already importable, so the steady-state cost is one
        # subprocess.
        install(model_id, list(BASELINE_PACKAGES))
        if packages:
            install(model_id, packages)
        # After the install, not before: what makes torch wrong here is usually
        # a package's own pin, which only exists once that package is in.
        repair_torch_for_host(model_id)
        return py


_REQ_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)$")


def _bare_requirement(spec: str) -> Optional[str]:
    """Distribution name for an unpinned requirement, else None."""
    s = (spec or "").strip()
    if s.startswith("git+") or "://" in s:
        return None
    m = _REQ_NAME.match(s)
    return m.group(1) if m else None


def _satisfied(py: Path, names: list[str]) -> set[str]:
    """Which of these distributions the env already has installed."""
    if not names:
        return set()
    code = (
        "import json,sys\n"
        "from importlib.metadata import distribution\n"
        "have=[]\n"
        "for n in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        distribution(n)\n"
        "        have.append(n)\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps(have))\n"
    )
    try:
        out = subprocess.check_output(
            [str(py), "-c", code, json.dumps(names)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return set(json.loads(out.strip() or "[]"))
    except Exception:
        return set()


#: A recipe writes `"xcodec2==0.1.5 --no-deps"` to get the package without its
#: dependency closure. Research TTS packages routinely hard-pin the torch they
#: were developed against — xcodec2 pins `torch==2.5.0`, which has no sm_120
#: kernels — and a hard pin cannot be overridden by listing a different torch
#: alongside it: uv resolves the batch atomically and simply fails, and the
#: per-package retry below would then install the pin on its own and silently
#: replace this env's working CUDA torch with one that cannot see the GPUs.
#: Declaring the real imports separately and taking the package bare is the only
#: way to say "I want this code, not its opinion about torch".
_NO_DEPS = "--no-deps"


def _split_flags(spec: str) -> tuple[str, list[str]]:
    """Separate a requirement from any trailing installer flags."""
    parts = (spec or "").split()
    requirement = [p for p in parts if not p.startswith("-")]
    flags = [p for p in parts if p.startswith("-")]
    return (" ".join(requirement), flags)


def install(model_id: str, packages: list[str]) -> None:
    """Install packages into this model's venv, skipping ones already done."""
    state = _read_state(model_id)
    done = set(state.get("installed") or [])
    todo = [p for p in packages if p and p not in done]
    if not todo:
        return
    py = env_python(model_id)

    # Anything carrying flags is resolved on its own; batching it would apply
    # the flag to the whole set.
    flagged = [p for p in todo if _split_flags(p)[1]]
    todo = [p for p in todo if p not in flagged]

    # Never reinstall an unpinned package the env already has: an earlier batch
    # may have pulled a CUDA torch from the cu128 index, and a fresh PyPI wheel
    # would replace it with the CPU-only build.
    bare = {p: _bare_requirement(p) for p in todo}
    have = _satisfied(py, sorted({n for n in bare.values() if n}))
    inherited = [p for p, n in bare.items() if n and n in have]
    if inherited:
        print(f"  [tts_env] {model_id}: reusing existing {' '.join(inherited)}")
        state["installed"] = sorted(done | set(inherited))
        _write_state(model_id, state)
        done |= set(inherited)
        todo = [p for p in todo if p not in inherited]
    if todo:
        print(f"  [tts_env] {model_id}: installing {' '.join(todo)}")
        if _pip_install(py, todo):
            done |= set(todo)
        else:
            # uv resolves the batch atomically, so one bad name (a system
            # package the model card mentions, say) blocks everything. Retry
            # individually and keep whatever is real; a genuinely required
            # package surfaces later as a precise ImportError instead of an
            # opaque resolver failure.
            ok, failed = [], []
            for pkg in todo:
                (ok if _pip_install(py, [pkg]) else failed).append(pkg)
            if failed:
                print(f"  [tts_env] {model_id}: skipped uninstallable "
                      f"{' '.join(failed)}")
            if not ok:
                raise EnvError(
                    f"no package could be installed in {model_id} env: "
                    f"{' '.join(todo)}"
                )
            done |= set(ok)
        state["installed"] = sorted(done)
        _write_state(model_id, state)

    # Last, so nothing they bring can perturb the resolution above — and, for
    # the --no-deps case, so the dependencies the recipe declared by hand are
    # already in place by the time the bare package lands on top of them.
    for spec in flagged:
        requirement, flags = _split_flags(spec)
        print(f"  [tts_env] {model_id}: installing {requirement} ({' '.join(flags)})")
        if not _pip_install(py, [*flags, requirement]):
            raise EnvError(f"could not install {spec} in {model_id} env")
        done.add(spec)
        state["installed"] = sorted(done)
        _write_state(model_id, state)


# Where to get a torch built for this host's GPUs when the one PyPI serves is
# too old. Overridable because the right index moves with the CUDA runtime; the
# default is the oldest one that carries sm_120 (Blackwell) kernels.
TORCH_INDEX_URL = os.getenv(
    "AXORY_TORCH_INDEX_URL", "https://download.pytorch.org/whl/cu128"
)

# Reports the env's torch, its CUDA build, and every GPU architecture it was
# compiled for. Written as one line so it can be handed straight to `-c`.
_ARCH_PROBE = (
    "import json,sys\n"
    "try:\n"
    "    import torch\n"
    "except Exception:\n"
    "    print('{}'); sys.exit(0)\n"
    "print(json.dumps({'version': torch.__version__,\n"
    "                  'cuda': torch.version.cuda,\n"
    "                  'arch': list(torch.cuda.get_arch_list())}))\n"
)


def host_gpu_arch() -> Optional[str]:
    """This machine's compute capability as torch spells it, e.g. `sm_120`.

    Read from `nvidia-smi` rather than by importing torch, because the whole
    point is to run before any torch is known to be usable — and importing the
    parent's torch here would cost a couple of seconds and a CUDA context in a
    process that only wants a version number.
    """
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = (done.stdout or "").strip().splitlines()
    if not first:
        return None
    try:
        major, minor = first[0].strip().split(".")
        return f"sm_{int(major)}{int(minor)}"
    except ValueError:
        return None


def repair_torch_for_host(model_id: str) -> bool:
    """Replace an isolated env's torch if it has no kernels for these GPUs.

    A venv on a different Python version than the parent cannot inherit the
    shared site-packages, so it installs torch from PyPI — and PyPI's default
    wheel is several CUDA releases behind. On this host that means a
    `torch==2.6.0+cu124` whose newest architecture is `sm_90`, and every model
    in it dies at load with "no kernel image is available for execution on the
    device". Chatterbox failed exactly that way, and so did most of the other
    isolated environments; it is not a per-model problem and should not be
    fixed per-model.

    Worse, the trigger is often a package's own pin: `chatterbox-tts` requires
    `torch==2.6.0`, so no index choice at install time helps. The pin is
    therefore overridden afterwards, deliberately, because a pinned torch that
    cannot run on the only GPUs present is not a constraint worth honouring.

    Returns True if torch was replaced and the env now supports this host.
    """
    arch = host_gpu_arch()
    if arch is None:
        return False  # no NVIDIA GPU visible; nothing to be wrong about

    def probe() -> dict:
        try:
            out = subprocess.check_output(
                [str(env_python(model_id)), "-c", _ARCH_PROBE],
                text=True, stderr=subprocess.DEVNULL, timeout=180,
            )
            return json.loads(out.strip() or "{}")
        except Exception:
            return {}

    before = probe()
    # No torch, or a CPU-only build the recipe presumably wanted: not our call.
    if not before or not before.get("cuda") or not before.get("arch"):
        return False
    if arch in before["arch"]:
        return False

    state = _read_state(model_id)
    if state.get("torch_repair_failed"):
        return False  # tried once, did not help; do not pay for it every load

    print(
        f"  [tts_env] {model_id}: torch {before.get('version')} has no {arch} "
        f"kernels (built for {', '.join(before['arch'][-3:])}); "
        f"reinstalling from {TORCH_INDEX_URL}"
    )
    # torchaudio unconditionally: it is version-locked to torch, and leaving a
    # 2.6.0 torchaudio beside a 2.11 torch fails at import rather than at load,
    # which is a worse error in a harder place to read it.
    packages = ["torch", "torchaudio"]
    if "torchvision" in json.dumps(state.get("installed") or []):
        packages.append("torchvision")
    ok = _pip_install(
        env_python(model_id),
        ["--index-url", TORCH_INDEX_URL, "--upgrade", *packages],
    )
    after = probe() if ok else {}
    if not ok or arch not in (after.get("arch") or []):
        state["torch_repair_failed"] = True
        _write_state(model_id, state)
        print(f"  [tts_env] {model_id}: torch repair did not take; leaving as-is")
        return False

    print(f"  [tts_env] {model_id}: torch now {after.get('version')} with {arch}")
    state["torch_repaired"] = after.get("version")
    _write_state(model_id, state)
    return True


def _pip_install(py: Path, packages: list[str]) -> bool:
    try:
        subprocess.check_call(
            [*_uv(), "pip", "install", "--python", str(py), "-q", *packages],
            stdout=sys.stderr,
            stderr=sys.stderr,
            preexec_fn=die_with_parent,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def module_available(model_id: str, module: str) -> bool:
    py = env_python(model_id)
    if not py.exists():
        return False
    code = (
        "import importlib.util,sys;"
        f"sys.exit(0 if importlib.util.find_spec({module!r}) else 1)"
    )
    try:
        return subprocess.call(
            [str(py), "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) == 0
    except Exception:
        return False


def _apply_espeak_env(env: dict) -> None:
    """Ensure phonemizer can find espeak in isolated recipe subprocesses."""
    if env.get("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return
    try:
        import espeakng_loader

        lib = str(espeakng_loader.get_library_path())
        data = Path(str(espeakng_loader.get_data_path()))
        env["PHONEMIZER_ESPEAK_LIBRARY"] = lib
        env["ESPEAK_DATA_PATH"] = str(
            data.parent if data.name == "espeak-ng-data" else data
        )
    except Exception:
        pass


class RecipeWorker:
    """A recipe loaded in an isolated interpreter, kept warm between calls."""

    def __init__(
        self,
        model_id: str,
        recipe_path: Path,
        device: str,
        *,
        load_model_id: Optional[str] = None,
        extra_paths: Optional[list[str]] = None,
    ):
        self.model_id = model_id
        # Answered by the child's `load` reply; assumed absent until then so a
        # worker that failed to load can still be interrogated safely.
        self.supports_batch = False
        self.max_batch = 0
        # load_model_id may be a local snapshot path (Windows Path/repo-id workaround).
        load_id = load_model_id or model_id
        py = env_python(model_id)
        if not py.exists():
            raise EnvError(f"no isolated env for {model_id}; call ensure_env first")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        _apply_espeak_env(env)
        if extra_paths:
            prior = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(
                [p for p in [*extra_paths, prior] if p]
            )

        self.proc = subprocess.Popen(
            [str(py), "-X", "utf8", str(WORKER_SCRIPT), str(recipe_path), load_id, device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            preexec_fn=die_with_parent,
            # Give the child its own process group so that `_kill_tree` can
            # take its descendants with it. Killing the worker alone is not
            # enough: vLLM spawns its engine core as a *grandchild*, and
            # `PR_SET_PDEATHSIG` only ever covers one generation. One such core
            # was found still holding 30 GB on an otherwise idle card forty
            # minutes after the worker that started it had been killed.
            start_new_session=True,
        )
        _ACTIVE_PIDS.add(self.proc.pid)
        self._lines: queue.Queue = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        try:
            for line in self.proc.stdout:  # type: ignore[union-attr]
                self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def _rpc(self, payload: dict, timeout: int) -> dict:
        if self.proc.poll() is not None:
            raise EnvError(f"recipe process exited (code {self.proc.returncode})")
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")  # type: ignore[union-attr]
            self.proc.stdin.flush()  # type: ignore[union-attr]
        except (BrokenPipeError, OSError) as exc:
            raise EnvError(f"recipe process is gone: {exc}") from exc

        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self.close()
                raise EnvError(
                    f"recipe {payload.get('cmd')!r} timed out after {timeout}s"
                ) from None
            if line is None:
                raise EnvError(
                    f"recipe process died during {payload.get('cmd')!r} "
                    f"(code {self.proc.poll()})"
                )
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except ValueError:
                # Stray output on the protocol channel — ignore and keep reading.
                continue

    @staticmethod
    def _check(resp: dict) -> dict:
        if resp.get("ok"):
            return resp
        detail = resp.get("traceback") or ""
        raise RuntimeError(resp.get("error") or "isolated recipe failed", detail)

    def load(self) -> None:
        resp = self._check(
            self._rpc({"cmd": "load"}, _timeout("TTS_ENV_LOAD_TIMEOUT", 1800))
        )
        # Older workers answer a bare {"ok": true}, so absence means "no batch".
        self.supports_batch = bool(resp.get("batch"))
        self.max_batch = int(resp.get("max_batch") or 0)

    def synthesize(
        self,
        text: str,
        out_wav: str,
        *,
        voice_id: str = "default",
        language: str = "Auto",
    ) -> Optional[int]:
        resp = self._check(
            self._rpc(
                {
                    "cmd": "synth",
                    "text": text,
                    "out_wav": str(out_wav),
                    "voice_id": voice_id,
                    "language": language,
                },
                _timeout("TTS_ENV_SYNTH_TIMEOUT", 900),
            )
        )
        return resp.get("sample_rate")

    def synthesize_batch(
        self,
        texts: Sequence[str],
        out_wavs: Sequence[str],
        *,
        voice_ids: Optional[Sequence[str]] = None,
        languages: Optional[Sequence[str]] = None,
    ) -> list:
        """Speak N utterances in one call. Only valid when `supports_batch`.

        The per-call timeout scales with the batch: a batch of sixteen is one
        `generate()` and does not take sixteen times as long, but it is not free
        either, and a fixed 900 s that was generous for one clip is a coin flip
        for sixteen.
        """
        if not self.supports_batch:
            raise EnvError("this recipe has no synthesize_batch")
        count = len(texts)
        items = [
            {
                "text": texts[i],
                "out_wav": str(out_wavs[i]),
                "voice_id": (voice_ids[i] if voice_ids else "default") or "default",
                "language": (languages[i] if languages else "Auto") or "Auto",
            }
            for i in range(count)
        ]
        base = _timeout("TTS_ENV_SYNTH_TIMEOUT", 900)
        # Capped at four times the single-clip budget: past that the batch is
        # not slow, it is wedged, and waiting longer only delays the restart.
        timeout = min(base * 4, base + base // 4 * max(0, count - 1))
        resp = self._check(
            self._rpc({"cmd": "synth_batch", "items": items}, timeout)
        )
        return list(resp.get("sample_rates") or [None] * count)

    def close(self) -> None:
        confirmed_dead = False
        try:
            if self.proc.poll() is not None:
                confirmed_dead = True
            else:
                try:
                    self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")  # type: ignore[union-attr]
                    self.proc.stdin.flush()  # type: ignore[union-attr]
                    self.proc.wait(timeout=15)
                    confirmed_dead = True
                except Exception:
                    _kill_tree(self.proc.pid, _SIGKILL)
                    try:
                        # kill() only sends the signal — it does not confirm
                        # the process actually exited. Observed live: a
                        # subprocess can sit alive for many minutes after
                        # SIGKILL if it's mid-CUDA/driver teardown, still
                        # holding GPU memory the whole time. Without this
                        # wait, the finally block below would untrack it
                        # immediately regardless, making it permanently
                        # invisible to reap_orphaned_recipe_workers() even
                        # though the OS process is still very much alive.
                        self.proc.wait(timeout=10)
                        confirmed_dead = True
                    except Exception:
                        confirmed_dead = False
        finally:
            if confirmed_dead:
                _ACTIVE_PIDS.discard(self.proc.pid)
            # else: deliberately leave it tracked in _ACTIVE_PIDS — a later
            # reap_orphaned_recipe_workers() sweep gets another chance at it
            # instead of this close() call silently losing track of a PID
            # that never actually died.

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def reap_orphaned_recipe_workers(protected_pids: Optional[set] = None) -> int:
    """Force-kill any tracked RecipeWorker child that's still alive, except
    ones named in protected_pids.

    NOT safe to call unconditionally with protected_pids=None: hf_tts_solver.py
    can legitimately keep MAX_WARM_TTS_BACKENDS (default 2) different models'
    RecipeWorkers alive at once per worker process, reused across many later
    jobs — those PIDs sit in _ACTIVE_PIDS the entire time they're cached and
    wanted, same as a genuine leftover would. A blind sweep can't tell "still
    legitimately warm" apart from "should be dead" from PID membership alone,
    so it would evict-and-reload a perfectly good cached backend on every
    unrelated job failure — defeating the whole point of that cache and, far
    worse, actually killing a sibling backend that could be mid-synthesis for
    a DIFFERENT model this same worker is about to resume using next.
    Callers with a warm-cache concept (hf_tts_solver.currently_warm_pids())
    MUST pass their current set here so those survive. Only a caller that
    provably has no such cache (or has already fully cleared it) may omit
    protected_pids. Returns how many were reaped.
    """
    import signal as _signal

    # SIGKILL doesn't exist on Windows; fall back to SIGTERM there so this
    # stays testable off the Linux VMs it actually runs on in production.
    _kill_signal = getattr(_signal, "SIGKILL", _signal.SIGTERM)
    protected = protected_pids or set()

    reaped = 0
    for pid in list(_ACTIVE_PIDS):
        if pid in protected:
            continue
        try:
            os.kill(pid, 0)  # raises OSError if the PID is gone
        except OSError:
            _ACTIVE_PIDS.discard(pid)
            continue
        # The whole group, not just the leader: a worker's own children — vLLM
        # engine cores above all — are reparented to init when it dies and then
        # sit on their GPU allocation indefinitely.
        _kill_tree(pid, _kill_signal)
        reaped += 1
        _ACTIVE_PIDS.discard(pid)
    return reaped
