"""Keep a 250 GB disk alive through a 590 GB run.

The arithmetic does not work without continuous eviction: 3,400 audio-hours is
roughly 590 GB of FLAC, and 84 sets of model weights is another 400-700 GB if
nothing is ever deleted. The volume is 242 GB. So this module does two things
throughout the run — it applies back-pressure when staged audio outruns the
uploader, and it evicts weights and caches once they are no longer needed.

The design is watermark-based rather than "delete when full". By the time a disk
is actually full, `torch` has already died halfway through writing a checkpoint
and the run is over; cleanup has to start at 75% used and stop at 55%, so there
is always headroom for the largest single artefact in flight.

Eviction order is least-damaging-first: throwaway temporary files, then the
wheel caches `uv` and `pip` build up, then the Hugging Face cache for models
that are finished, then reference clips for languages no longer in play, then
old logs, and only last the isolated virtualenvs. Anything not yet uploaded is
never touched — losing generated audio to free space would be trading GPU-hours
for gigabytes, which is the wrong direction.

Global variables:
    PROTECTED_DIRS: paths eviction must never walk into.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from axory.alerts import alert
from axory.config import settings
from axory.logging_setup import event, get_logger

log = get_logger("axory.diskguard")

# Staged audio and the ledger are the two things whose loss costs real work.
PROTECTED_DIRS: tuple[Path, ...] = (
    settings.staging_dir,
    settings.corpus_dir,
)

_HF_CACHE = Path(
    os.getenv("HF_HOME")
    or os.getenv("HUGGINGFACE_HUB_CACHE")
    or (Path.home() / ".cache" / "huggingface")
)
_HF_HUB_CACHE = _HF_CACHE / "hub" if (_HF_CACHE / "hub").exists() else _HF_CACHE

# Above this, the run is minutes from dying; alert the operator rather than
# quietly grinding to a halt at 3 a.m.
_CRITICAL_FREE_GB = 8.0


@dataclass(frozen=True)
class DiskState:
    total_gb: float
    used_gb: float
    free_gb: float
    used_pct: float
    staging_gb: float

    def __str__(self) -> str:
        return (
            f"{self.used_gb:.1f}/{self.total_gb:.1f} GB used ({self.used_pct:.0%}), "
            f"{self.free_gb:.1f} GB free, staging {self.staging_gb:.2f} GB"
        )


def _dir_size_gb(path: Path) -> float:
    """Size of a directory tree in GB.

    Shells out to `du` because a staging tree with 100,000 small FLACs takes
    seconds to walk in Python and milliseconds in `du`, and this runs on a timer.
    """
    if not path.exists():
        return 0.0
    try:
        output = subprocess.run(
            ["du", "-sb", str(path)], capture_output=True, text=True, timeout=120,
        )
        if output.returncode == 0:
            return int(output.stdout.split()[0]) / 1e9
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        pass
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total / 1e9


def state() -> DiskState:
    usage = shutil.disk_usage(settings.work_dir if settings.work_dir.exists()
                              else settings.repo_root)
    return DiskState(
        total_gb=usage.total / 1e9,
        used_gb=usage.used / 1e9,
        free_gb=usage.free / 1e9,
        used_pct=usage.used / usage.total if usage.total else 1.0,
        staging_gb=_dir_size_gb(settings.staging_dir),
    )


# ---------------------------------------------------------------------------
# Eviction
# ---------------------------------------------------------------------------


def _remove(path: Path) -> float:
    """Delete a file or tree, returning the GB reclaimed."""
    for protected in PROTECTED_DIRS:
        try:
            if path == protected or protected in path.parents:
                log.debug("refusing to evict protected path %s", path)
                return 0.0
        except OSError:
            return 0.0
    try:
        if path.is_dir() and not path.is_symlink():
            size = _dir_size_gb(path)
            shutil.rmtree(path, ignore_errors=True)
        else:
            size = path.stat().st_size / 1e9
            path.unlink(missing_ok=True)
    except OSError as exc:
        log.debug("could not evict %s: %s", path, exc)
        return 0.0
    if size:
        log.info("evicted %s (%.2f GB)", path, size)
    return size


def purge_temp_files(older_than_sec: float = 3600.0) -> float:
    """Remove abandoned `.part` and `.tmp` files from crashed writers."""
    reclaimed = 0.0
    cutoff = time.time() - older_than_sec
    for root in (settings.staging_dir, settings.weights_dir, settings.refspk_dir):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix not in (".part", ".tmp", ".incomplete"):
                continue
            try:
                if path.stat().st_mtime > cutoff:
                    continue
                reclaimed += path.stat().st_size / 1e9
                path.unlink(missing_ok=True)
            except OSError:
                continue
    if reclaimed:
        log.info("purged %.2f GB of abandoned temporary files", reclaimed)
    return reclaimed


def evict_model_weights(model_slug: str, repo_ids: Iterable[str] = ()) -> float:
    """Delete a finished model's weights and Hub cache.

    Called as soon as a model's target hours are met. Weights are the largest
    single consumer on this disk — a 7B model in bf16 is 15 GB, and there are 84
    of them — and once a model is done its weights have no further use.
    """
    reclaimed = 0.0
    local = settings.weights_dir / model_slug
    if local.exists():
        reclaimed += _remove(local)

    for repo_id in repo_ids:
        # huggingface_hub names cache dirs `models--org--name`.
        cache_name = "models--" + repo_id.replace("/", "--")
        candidate = _HF_HUB_CACHE / cache_name
        if candidate.exists():
            reclaimed += _remove(candidate)

    if reclaimed:
        event("disk.weights_evicted", model=model_slug, gb=round(reclaimed, 2))
    return reclaimed


def purge_hf_cache(keep: Iterable[str] = ()) -> float:
    """Drop every cached Hub repo except the ones still in use."""
    if not _HF_HUB_CACHE.exists():
        return 0.0
    protected = {"models--" + repo.replace("/", "--") for repo in keep}
    protected |= {"datasets--" + repo.replace("/", "--") for repo in keep}
    reclaimed = 0.0
    for entry in _HF_HUB_CACHE.iterdir():
        if not entry.is_dir() or entry.name in protected:
            continue
        if not entry.name.startswith(("models--", "datasets--")):
            continue
        reclaimed += _remove(entry)
    if reclaimed:
        log.info("purged %.2f GB from the Hugging Face cache", reclaimed)
    return reclaimed


def purge_build_caches(aggressive: bool = False) -> float:
    """Drop the wheel caches `uv` and `pip` accumulate while building venvs.

    This belongs at the very front of the ladder and was the one rung missing
    from it. Every isolated venv the solver builds pulls its own torch, nvidia-*
    and triton wheels, and `uv` keeps an unpacked copy of each; after thirty
    models the store was 66 GB, of which 14 GB was not hardlinked into any live
    venv and 8.6 GB more sat in pip's cache. Nothing in either is work — the
    worst case from deleting a wheel is downloading it again — whereas the rung
    below throws away model weights that cost minutes to re-fetch, and the last
    rung throws away virtualenvs that cost minutes to rebuild.

    Left unswept it actively breaks the run rather than merely wasting space.
    The sweep was firing every couple of minutes during `resolve`, finding the
    wheel caches invisible, and evicting weights it had downloaded seconds
    earlier — 18.7 GB of VibeVoice and 6.4 GB of Dia in a single sweep — so the
    next model re-downloaded them and tripped the watermark again.

    `uv cache prune` first: it drops only unreferenced entries. `clean`, which
    empties the store outright, is kept for `aggressive`; that is safe even with
    venvs still on disk, because uv hardlinks rather than copies and the files
    survive as long as one link does.
    """
    reclaimed = 0.0
    uv_cache = Path(os.getenv("UV_CACHE_DIR") or (Path.home() / ".cache" / "uv"))
    pip_cache = Path(os.getenv("PIP_CACHE_DIR") or (Path.home() / ".cache" / "pip"))

    for command, path in (
        (["uv", "cache", "clean" if aggressive else "prune"], uv_cache),
        (["pip", "cache", "purge"], pip_cache),
    ):
        if not path.exists():
            continue
        before = _dir_size_gb(path)
        try:
            subprocess.run(
                command, capture_output=True, text=True, timeout=600, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            # No `uv` on PATH, or a version without `cache prune`. The cache is
            # derived data either way, so removing the tree is a fine fallback.
            log.debug("%s failed (%s); removing %s directly", command[0], exc, path)
            reclaimed += _remove(path)
            continue
        reclaimed += max(0.0, before - _dir_size_gb(path))

    if reclaimed:
        log.info("purged %.2f GB of wheel caches", reclaimed)
        event("disk.build_caches_purged", gb=round(reclaimed, 2))
    return reclaimed


def purge_reference_clips(keep_languages: Iterable[str] = ()) -> float:
    """Drop downloaded reference audio for languages no longer being generated.

    An empty `keep_languages` means "the caller does not know", not "no language
    is in play", and the difference is not academic: during resolve pass 3 the
    guard was handed an empty set and deleted `work/refspk/en`, `zh` and `hi`
    while the next model in the queue was about to probe with a clip from `en`.
    It reclaimed 0.00 GB doing it. Reference clips are inputs, they are three
    orders of magnitude smaller than the weights on the rung above, and this
    rung has never been the reason the disk filled up.
    """
    keep = set(keep_languages)
    if not keep:
        log.debug("skipping reference-clip eviction: no active languages reported")
        return 0.0
    reclaimed = 0.0
    if not settings.refspk_dir.exists():
        return 0.0
    for entry in settings.refspk_dir.iterdir():
        if entry.is_dir() and entry.name not in keep:
            reclaimed += _remove(entry)
    return reclaimed


def purge_isolated_envs(keep: Iterable[str] = (), keep_recent: int = 8) -> float:
    """Drop the solver's per-model virtualenvs, least recently used first.

    The solver's last tier gives a model its own venv so its dependencies cannot
    fight the shared one, and some of those venvs carry a private copy of torch.
    That is the right trade at three models and impossible at eighty-four, so
    the oldest ones are evicted under pressure.

    Deleting a venv is safe but not free: the model that needed it has to
    rebuild it the next time it loads, which takes minutes. So this sits late in
    the ladder, after caches and logs, and always keeps the most recently used
    ones plus anything named in `keep`.
    """
    root = settings.venvs_dir
    if not root.exists():
        return 0.0
    protected = {name.replace("/", "_") for name in keep}
    envs = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name not in protected),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    reclaimed = 0.0
    for path in envs[keep_recent:]:
        reclaimed += _remove(path)
    if reclaimed:
        log.info("purged %.2f GB of isolated model virtualenvs", reclaimed)
    return reclaimed


def purge_old_logs(keep: int = 10, *, min_age_sec: float = 86400.0,
                   min_bytes: int = 8 * 1024 * 1024) -> float:
    """Keep recent log files; the operator asked for verbose logs, not infinite ones.

    Count alone is the wrong test. On its first outing this rung deleted eleven
    logs from the run that was still in progress — including the reference-clip
    build log — and reclaimed 0.00 GB, because a text log is kilobytes and the
    thing filling the disk was a 19 GB checkpoint two rungs up. A log now has to
    be old *and* big enough to matter before it goes: the operator's stated
    reason for wanting verbose logs is looking back at what happened, and what
    happened most recently is what they will look at.
    """
    if not settings.log_dir.exists():
        return 0.0
    files = sorted(
        (p for p in settings.log_dir.glob("*.log*") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    cutoff = time.time() - min_age_sec
    reclaimed = 0.0
    for path in files[keep:]:
        try:
            info = path.stat()
        except OSError:
            continue
        if info.st_mtime > cutoff or info.st_size < min_bytes:
            continue
        reclaimed += _remove(path)
    return reclaimed


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


class DiskGuard:
    """Watermark-driven cleanup plus back-pressure for the generation loop."""

    def __init__(
        self,
        *,
        active_repos: Optional[Callable[[], set[str]]] = None,
        active_languages: Optional[Callable[[], set[str]]] = None,
        drain: Optional[Callable[[], None]] = None,
    ) -> None:
        # Callables rather than values: what is "active" changes minute to
        # minute as models start and finish, and the guard runs on a timer.
        self.active_repos = active_repos or (lambda: set())
        self.active_languages = active_languages or (lambda: set())
        self.drain = drain
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_state: Optional[DiskState] = None

    def check(self) -> DiskState:
        current = state()
        self.last_state = current
        log.debug("disk: %s", current)
        return current

    def sweep(self, aggressive: bool = False) -> float:
        """Run the eviction ladder until back under the low watermark."""
        with self._lock:
            before = state()
            log.warning("disk sweep starting: %s", before)
            reclaimed = purge_temp_files(older_than_sec=600.0)

            # Wheel caches before weights: both are re-downloadable, but the
            # wheel cache is bigger, is never read during generation, and does
            # not send a model that is mid-resolve back to the Hub.
            if state().used_pct > settings.disk_low_water_pct:
                reclaimed += purge_build_caches(aggressive=aggressive)
            if state().used_pct > settings.disk_low_water_pct:
                reclaimed += purge_hf_cache(keep=self.active_repos())
            if state().used_pct > settings.disk_low_water_pct:
                reclaimed += purge_reference_clips(keep_languages=self.active_languages())
            if state().used_pct > settings.disk_low_water_pct:
                reclaimed += purge_old_logs(
                    keep=10 if not aggressive else 3,
                    # Under real pressure a log from an hour ago is fair game,
                    # but never one that is still being written.
                    min_age_sec=86400.0 if not aggressive else 3600.0,
                    min_bytes=8 * 1024 * 1024 if not aggressive else 1024 * 1024,
                )
            if state().used_pct > settings.disk_low_water_pct:
                reclaimed += purge_isolated_envs(
                    keep=self.active_repos(), keep_recent=8 if not aggressive else 2
                )

            after = state()
            log.warning(
                "disk sweep reclaimed %.2f GB: %s -> %s", reclaimed, before, after
            )
            event(
                "disk.sweep", reclaimed_gb=round(reclaimed, 2),
                free_gb=round(after.free_gb, 1), used_pct=round(after.used_pct, 3),
            )
            if after.free_gb < _CRITICAL_FREE_GB:
                alert(
                    "Axory: disk critically low",
                    f"Only {after.free_gb:.1f} GB free after a sweep reclaimed "
                    f"{reclaimed:.1f} GB. Generation is blocked.",
                    key="disk-critical",
                )
            return reclaimed

    def wait_for_space(self, timeout: float = 1800.0, poll: float = 5.0) -> bool:
        """Block until there is room to write more audio.

        This is the back-pressure that keeps generation from outrunning the
        uploader. Returns False if space never appeared within `timeout`, which
        the caller should treat as a blocker rather than a reason to keep going.
        """
        deadline = time.time() + timeout
        swept = False
        warned = False
        while time.time() < deadline:
            current = self.check()
            room = (
                current.free_gb >= settings.min_free_gb
                and current.staging_gb <= settings.max_staging_gb
                and current.used_pct < settings.disk_high_water_pct
            )
            if room:
                return True
            if not warned:
                log.warning(
                    "generation paused for disk: %s (need >=%.0f GB free, "
                    "staging <=%.0f GB, used <%.0f%%)",
                    current, settings.min_free_gb, settings.max_staging_gb,
                    settings.disk_high_water_pct * 100,
                )
                warned = True
            # Draining the uploader is the cheap fix when the problem is staged
            # audio rather than caches; sweep only if that was not enough.
            if self.drain is not None and current.staging_gb > settings.max_staging_gb:
                self.drain()
            elif not swept:
                self.sweep()
                swept = True
            time.sleep(poll)

        final = self.check()
        log.error("disk did not free up within %.0fs: %s", timeout, final)
        alert(
            "Axory: blocked on disk space",
            f"Waited {timeout:.0f}s and still {final}. Generation is stalled.",
            key="disk-blocked",
        )
        return False

    # -- background monitor -------------------------------------------------

    def start(self, interval: float = 60.0) -> "DiskGuard":
        if self._thread is not None:
            return self
        def loop() -> None:
            while not self._stop.wait(interval):
                try:
                    current = self.check()
                    if current.used_pct >= settings.disk_high_water_pct:
                        self.sweep()
                except Exception:
                    log.exception("disk monitor iteration failed")
        self._thread = threading.Thread(target=loop, name="diskguard", daemon=True)
        self._thread.start()
        log.info("disk guard started (high=%.0f%% low=%.0f%% min_free=%.0f GB)",
                 settings.disk_high_water_pct * 100,
                 settings.disk_low_water_pct * 100, settings.min_free_gb)
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def __enter__(self) -> "DiskGuard":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()
