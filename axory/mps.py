"""CUDA MPS: let several worker processes share a GPU instead of time-slicing it.

Without MPS the driver round-robins whole time slices between processes on one
card. Two workers therefore run at half speed each and the card's throughput is
unchanged — which is exactly what the instance ladder measured before this
module existed: Orpheus settled at two instances (one per GPU) because a third
bought nothing, and Fish S2-Pro's two instances came to 0.157 + 0.158 = the same
0.314 a single instance managed alone.

MPS replaces that with one server process per user per GPU that multiplexes
every client's kernels into a single context, so idle SM time from one worker is
filled by another. Measured here, on the two RTX PRO 6000s:

    Fish S2-Pro  1 inst          0.316  ->  2 inst + MPS + compile   ~0.52   (+65%)
    Orpheus TTS  x2/b16  27.27   ->  x12/b16 + MPS            44.58          (+63%)

Two models with opposite bottlenecks — S2-Pro is launch-latency bound at 7 tok/s
and under 2% of memory bandwidth, Orpheus is a batching transformer that was
already saturating one context — and both gain about the same, so this is worth
turning on for the whole run rather than case by case.

NOT FATAL IF UNAVAILABLE. A missing control binary, a driver that refuses, a
daemon someone else already owns: each of these makes the run slower and none of
them makes it wrong. Every failure path here logs and returns, and the caller
proceeds on the ordinary time-sliced path.

THE PIPE DIRECTORY IS THE HANDLE. A client finds the server through
`CUDA_MPS_PIPE_DIRECTORY`, so the daemon and every worker must agree on it. This
module sets it in `os.environ` before spawning anything, and `ModelPool` builds
its workers' environment from `os.environ`, so it reaches them by inheritance.
Setting it after the first worker starts would leave that worker outside the
server and quietly measuring something else.
"""
from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterator, Optional

from axory.config import settings

log = logging.getLogger("axory.mps")

CONTROL = "nvidia-cuda-mps-control"

# The daemon holds no state worth keeping between runs and the pipes are named
# sockets, so this lives under the run directory rather than the default
# /tmp/nvidia-mps — two Axory runs on one box then cannot fight over one server.
_PIPE_DIR = settings.work_dir / "mps" / "pipe"
_LOG_DIR = settings.work_dir / "mps" / "log"

_ENV = {
    "CUDA_MPS_PIPE_DIRECTORY": str(_PIPE_DIR),
    "CUDA_MPS_LOG_DIRECTORY": str(_LOG_DIR),
}


def available() -> bool:
    return shutil.which(CONTROL) is not None


def _control(command: str, timeout: float = 15.0) -> subprocess.CompletedProcess:
    """Send one command to the control daemon over its stdin protocol."""
    return subprocess.run(
        [CONTROL],
        input=command + "\n",
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, **_ENV},
    )


def running() -> bool:
    """Whether a control daemon is answering on our pipe directory."""
    if not available():
        return False
    try:
        result = _control("get_server_list", timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return False
    # An absent daemon prints an error to stderr and exits non-zero; a live one
    # prints the server list, which is empty until the first client connects.
    return result.returncode == 0


def start(gpus: Optional[str] = None) -> bool:
    """Start the control daemon and point this process's children at it.

    Returns whether MPS is usable afterwards. `os.environ` is updated either
    way when the daemon is up, including the case where it was already up.
    """
    if not available():
        log.warning("%s is not installed; running without MPS (workers on one "
                    "GPU will time-slice rather than share it)", CONTROL)
        return False

    _PIPE_DIR.mkdir(parents=True, exist_ok=True)
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    # 0700: the pipes are the access control. Anyone who can open them can
    # submit work into our server's context.
    for path in (_PIPE_DIR, _LOG_DIR):
        with contextlib.suppress(OSError):
            path.chmod(0o700)

    if running():
        log.info("CUDA MPS control daemon already running on %s", _PIPE_DIR)
        os.environ.update(_ENV)
        return True

    visible = gpus if gpus is not None else os.environ.get(
        "CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(settings.gpu_count))
    )
    env = {**os.environ, **_ENV, "CUDA_VISIBLE_DEVICES": visible}
    try:
        result = subprocess.run(
            [CONTROL, "-d"], capture_output=True, text=True, timeout=30.0, env=env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("could not start the CUDA MPS daemon (%s); "
                    "continuing without it", exc)
        return False

    if result.returncode != 0 or not running():
        detail = (result.stderr or result.stdout or "").strip()[:300]
        log.warning("CUDA MPS daemon refused to start%s; continuing without it",
                    f": {detail}" if detail else "")
        return False

    os.environ.update(_ENV)
    log.info("CUDA MPS enabled for GPUs %s (pipes in %s)", visible, _PIPE_DIR)
    return True


def stop() -> None:
    """Shut the daemon down and unset the client variables.

    Left running, the daemon silently changes how every later CUDA process on
    this box behaves, including ones that have nothing to do with Axory. A run
    that turned it on turns it off.
    """
    if not available():
        return
    try:
        if running():
            _control("quit", timeout=30.0)
            log.info("CUDA MPS control daemon stopped")
    except (OSError, subprocess.SubprocessError) as exc:
        # A daemon that will not quit is a leak, not a failure of the run whose
        # results are already written. Say so loudly and let the caller finish.
        log.warning("CUDA MPS daemon did not stop cleanly (%s); it may still be "
                    "running on %s — `echo quit | %s` to clear it",
                    exc, _PIPE_DIR, CONTROL)
    for key in _ENV:
        os.environ.pop(key, None)


@contextlib.contextmanager
def session(enabled: bool = True) -> Iterator[bool]:
    """Hold MPS up for the duration of a run, and take it down afterwards.

    Yields whether it is actually on, so a caller can record the fact next to
    whatever it measured — an RTF from a ladder run under MPS does not describe
    the same machine as one without it.
    """
    if not enabled:
        log.info("MPS disabled by request; workers sharing a GPU will time-slice")
        yield False
        return
    # Another process (a second run lane, say) may already own the daemon;
    # taking it down when this session ends would kill that process's workers
    # mid-batch. Only the session that started it stops it.
    owned = not running()
    active = start()
    try:
        yield active
    finally:
        # AXORY_MPS_KEEP=1 leaves the daemon up regardless, for runs split
        # across concurrent processes where any of them may finish first.
        if active and owned and not os.getenv("AXORY_MPS_KEEP"):
            stop()


def describe() -> str:
    return f"mps={'on' if running() else 'off'} pipes={_PIPE_DIR}"


def clear_stale(path: Optional[Path] = None) -> None:
    """Remove a pipe directory left behind by a killed daemon."""
    target = path or _PIPE_DIR
    if running():
        return
    with contextlib.suppress(OSError):
        for entry in target.iterdir():
            entry.unlink()
