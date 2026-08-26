"""Run many instances of a model in parallel, across both GPUs.

The operator asked to "maximize parallelization for small models (and number of
workers) whenever feasible ... even 10 instances of the same small model ... if
only it doesnt degrade throughput". Two RTX PRO 6000s hold ~191 GB between them,
and most models in the catalog are well under 2 GB, so the limit is rarely
memory — it is kernel contention, and the only honest way to find it is to
measure (`axory.smoke` does).

Each instance is a separate OS process pinned to one GPU by
`CUDA_VISIBLE_DEVICES`, fed from one shared queue. Work-stealing from a single
queue rather than a static split matters because utterance lengths vary by 3x;
a static split leaves half the instances idle at the end of every batch.

Crash handling is the point of the process boundary. A wedged or segfaulted
instance is detected, its in-flight clips are failed (never silently dropped —
they stay `planned` in the ledger and are retried), and a replacement is
spawned. A model whose instances keep dying is abandoned after
`MAX_INSTANCE_RESTARTS`, reported, and the run moves on.

Global variables:
    MAX_INSTANCE_RESTARTS: per-instance respawn budget before giving up.
    PARALLEL_LOADS: how many instances may initialise concurrently at startup.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from axory.config import _env, _env_bool, settings
from axory.logging_setup import event, get_logger
from axory.runners.base import SynthRequest

log = get_logger("axory.runners.pool")

MAX_INSTANCE_RESTARTS = 3

# How many instances may initialise at once after the first one has warmed
# the caches. Concurrent enough to hide the per-instance load latency, capped
# so that thirty-two simultaneous initialisations do not thrash the page cache.
PARALLEL_LOADS = 8
_LOAD_TIMEOUT_SEC = 3600.0     # cold model downloads can be tens of gigabytes
_SYNTH_TIMEOUT_SEC = 900.0
_STOP_GRACE_SEC = 20.0


def _apply_solver_llm_env(environment: dict) -> None:
    """Set the solver's recipe-LLM variables from axory's own configuration.

    The legacy solver reads `SCRIPT_LLM*` and `AUTO_TTS_LLM_*` straight from the
    environment, and this repo's `.env` still holds the previous machine's
    values — including a `SCRIPT_LLM_BASE_URL` pointing at an Ollama host that
    is not reachable from here. Inheriting those means every model that needs a
    generated recipe burns four 180-second connect timeouts before failing.
    Overwriting (not `setdefault`) is deliberate: axory's configuration wins.

    The `AXORY_SOLVER_LLM_*` variables are re-read here rather than taken from
    the frozen `settings` snapshot, because `axory resolve` starts its own vLLM
    server and only learns the port at runtime — it exports the base URL into
    this process and every worker spawned afterwards must pick it up.
    """
    enabled = _env_bool("AXORY_SOLVER_LLM", settings.solver_llm_enabled)
    environment["AUTO_TTS_LLM_SOLVE"] = "1" if enabled else "0"
    environment["AUTO_TTS_LLM_RETRIES"] = _env(
        "AXORY_SOLVER_LLM_RETRIES", str(settings.solver_llm_retries)
    )
    if not enabled:
        return
    environment["SCRIPT_LLM"] = _env(
        "AXORY_SOLVER_LLM_BACKEND", settings.solver_llm_backend
    )
    base_url = _env("AXORY_SOLVER_LLM_BASE_URL", settings.solver_llm_base_url)
    if base_url:
        environment["SCRIPT_LLM_BASE_URL"] = base_url
        # `llm_client` falls back to HF_TOKEN as the bearer token when no LLM
        # key is set, and a local vLLM started without --api-key rejects any
        # Authorization header it did not expect.
        environment["SCRIPT_LLM_API_KEY"] = _env("AXORY_SOLVER_LLM_API_KEY", "local")
    else:
        environment.pop("SCRIPT_LLM_BASE_URL", None)
    # SCRIPT_MODEL is backend-agnostic in the solver, so a stale Ollama model id
    # would be sent verbatim to Anthropic and rejected.
    model = _env("AXORY_SOLVER_LLM_MODEL", settings.solver_llm_model)
    if model:
        environment["SCRIPT_MODEL"] = model
    else:
        environment.pop("SCRIPT_MODEL", None)


def _apply_mps_env(environment: dict, spec: dict) -> None:
    """Keep vLLM and SGLang workers out of the MPS server.

    MPS pays off when several processes each leave the GPU partly idle, which
    is the normal case here: measured gains of +49% to +65% on Kokoro, Orpheus,
    Fish S2-Pro and OpenAudio S1-mini. An in-process engine is the opposite
    case. vLLM reserves ~90% of the card for its KV cache at startup — the
    ladder logs `one copy holds 93864 MB` and caps itself at one instance — so
    there is no second process for MPS to interleave with, and routing every
    kernel through the server adds latency to a decode loop that is already
    launch-bound. Maya1, the one row on a real vLLM engine, measured RTF 5.80
    at batch 4 natively and 1.55 through MPS: 3.7x slower for no benefit.

    Removing the pipe directory from the child's environment is the whole
    mechanism. A CUDA process with no `CUDA_MPS_PIPE_DIRECTORY` looks for a
    server in the default location, finds none, and initialises normally; the
    daemon stays up for the models that do want it.
    """
    if not environment.get("CUDA_MPS_PIPE_DIRECTORY"):
        return
    # The same test the smoke report prints, not merely "the sheet recommends
    # vLLM": a row whose engine is not installed, or that has no accel
    # descriptor, runs on ordinary transformers and should keep MPS.
    from axory.runners.accelerated import describe_support

    support = describe_support(spec)
    if not support["accelerated"]:
        return
    for key in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
        environment.pop(key, None)
    log.info("%s runs on %s in-process; keeping this worker off the MPS server",
             spec.get("name", "?"), support["framework"])


@dataclass
class ClipOutcome:
    """What happened to one clip, as reported by a worker instance."""

    clip_id: str
    ok: bool
    path: Optional[Path] = None
    duration_sec: float = 0.0
    sample_rate: int = 0
    bytes: int = 0
    reason: str = ""
    detail: str = ""
    stage: str = ""
    elapsed_sec: float = 0.0
    instance: int = -1


@dataclass
class PoolStats:
    started_at: float = 0.0
    clips_ok: int = 0
    clips_failed: int = 0
    audio_seconds: float = 0.0
    synth_seconds: float = 0.0
    batches: int = 0
    restarts: int = 0
    per_instance: dict = field(default_factory=dict)

    @property
    def wall_seconds(self) -> float:
        return max(1e-6, time.time() - self.started_at)

    @property
    def realtime_factor(self) -> float:
        """Audio-seconds produced per wall-second — the number that matters."""
        return self.audio_seconds / self.wall_seconds

    def summary(self) -> str:
        return (
            f"{self.clips_ok} ok / {self.clips_failed} failed, "
            f"{self.audio_seconds / 60:.1f} audio-min in {self.wall_seconds / 60:.1f} min "
            f"(RTF x{self.realtime_factor:.1f}), {self.restarts} restarts"
        )


class WorkerInstance:
    """One child process running one copy of the model."""

    def __init__(self, index: int, spec: dict, gpu: int, python: Optional[str] = None) -> None:
        self.index = index
        self.spec = dict(spec)
        self.gpu = gpu
        self.python = python or sys.executable
        self.process: Optional[subprocess.Popen] = None
        self.info: dict = {}
        self.restarts = 0
        self.clips = 0
        self._stderr_thread: Optional[threading.Thread] = None
        self._counter = 0

    @property
    def label(self) -> str:
        return f"{self.spec.get('name', '?')}#{self.index}"

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    # -- process management ------------------------------------------------

    def spawn(self) -> None:
        environment = dict(os.environ)
        # One visible GPU per instance: the child then always sees `cuda:0`, so
        # nothing downstream has to thread a device index through model code
        # that may or may not honour it.
        environment["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(settings.repo_root), environment.get("PYTHONPATH", "")])
        )
        environment["PYTHONUNBUFFERED"] = "1"
        # Sixteen instances each spinning up OMP threads on 56 cores is pure
        # contention; each gets a small fixed share instead.
        environment.setdefault("OMP_NUM_THREADS", "4")
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        if settings.hf_token:
            environment.setdefault("HF_TOKEN", settings.hf_token)
        # The solver's last tier builds a private venv per model, and by default
        # puts it in `.cache/envs` next to the legacy code. Each one can carry
        # its own torch, and there are 84 models against 250 GB of disk, so they
        # go under `work/` where the disk guard can see and account for them.
        environment.setdefault("TTS_ENV_DIR", str(settings.venvs_dir))
        _apply_solver_llm_env(environment)
        _apply_mps_env(environment, self.spec)
        # Recipes that can `torch.compile` read this. Inherited from whoever
        # started the pool, and defaulted off so that a recipe never pays a
        # multi-minute warmup nobody asked for.
        environment.setdefault("AXORY_TORCH_COMPILE",
                               os.getenv("AXORY_TORCH_COMPILE", "0"))

        log.info("spawning %s on GPU %d (%s)", self.label, self.gpu, self.python)
        self.process = subprocess.Popen(
            [self.python, "-u", "-m", "axory.runners.worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=str(settings.repo_root), env=environment, text=True, bufsize=1,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, name=f"stderr-{self.label}", daemon=True
        )
        self._stderr_thread.start()

        hello = self._read(timeout=120.0)
        if not hello or hello.get("op") != "hello":
            raise RuntimeError(f"{self.label} did not greet: {hello}")
        log.debug("%s hello: pid=%s python=%s",
                  self.label, hello.get("pid"), hello.get("python"))

    def _pump_stderr(self) -> None:
        """Forward the child's stderr into our log, line by line.

        Third-party model code logs load progress and warnings here; losing it
        would make a failed load unexplainable, and the operator asked for logs
        verbose enough to look back through.
        """
        process = self.process
        if process is None or process.stderr is None:
            return
        for line in process.stderr:
            text = line.rstrip()
            if text:
                log.debug("[%s] %s", self.label, text[:2000])

    def _read(self, timeout: float) -> Optional[dict]:
        """Read one protocol line, enforcing a deadline via a reader thread.

        A blocking `readline` on a hung child is unkillable; running it on a
        daemon thread lets the deadline actually expire.
        """
        process = self.process
        if process is None or process.stdout is None:
            return None
        box: list[Optional[str]] = [None]

        def read_line() -> None:
            try:
                box[0] = process.stdout.readline()  # type: ignore[union-attr]
            except Exception:
                box[0] = None

        thread = threading.Thread(target=read_line, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            return None
        raw = box[0]
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            log.error("[%s] unparseable protocol line: %s", self.label, raw[:400])
            return None

    def call(self, op: str, payload: Optional[dict] = None, timeout: float = 300.0) -> dict:
        if not self.alive or self.process is None or self.process.stdin is None:
            raise RuntimeError(f"{self.label} is not running")
        self._counter += 1
        message = {"op": op, "id": self._counter, **(payload or {})}
        self.process.stdin.write(json.dumps(message, ensure_ascii=False, default=str) + "\n")
        self.process.stdin.flush()
        response = self._read(timeout=timeout)
        if response is None:
            raise TimeoutError(f"{self.label} did not answer {op} within {timeout:.0f}s")
        return response

    def load(self, timeout: float = _LOAD_TIMEOUT_SEC) -> dict:
        response = self.call("load", {"spec": self.spec}, timeout=timeout)
        if not response.get("ok"):
            raise RuntimeError(
                f"{self.label} failed to load: {response.get('error', 'unknown')}"
            )
        self.info = response.get("info", {})
        log.info(
            "%s loaded in %.1fs (sr=%s batch=%s kind=%s)",
            self.label, response.get("load_sec", 0), self.info.get("sample_rate"),
            self.info.get("max_batch"), (self.info.get("extra") or {}).get("kind"),
        )
        return self.info

    def stop(self) -> None:
        if self.process is None:
            return
        try:
            if self.alive:
                self.call("close", timeout=_STOP_GRACE_SEC)
        except Exception:
            pass
        try:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=_STOP_GRACE_SEC)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass
        self.process = None


class ModelPool:
    """A fleet of instances of one model, fed from a single queue."""

    def __init__(
        self,
        spec: dict,
        *,
        instances: int = 1,
        batch_size: int = 1,
        gpus: Sequence[int] = (),
        python: Optional[str] = None,
        on_result: Optional[Callable[[ClipOutcome], None]] = None,
        load_timeout: float = _LOAD_TIMEOUT_SEC,
    ) -> None:
        self.spec = spec
        self.instances = max(1, instances)
        self.batch_size = max(1, batch_size)
        self.gpus = list(gpus) or list(range(settings.gpu_count))
        # Generous by default because a cold model can be a 30 GB download, but
        # `axory resolve` lowers it: there the whole point is to get through 84
        # models, and one that has not loaded in half an hour is a model to come
        # back to, not one to spend the afternoon on.
        self.load_timeout = load_timeout
        self.python = python
        self.on_result = on_result
        self.stats = PoolStats()

        self._queue: "queue.Queue[Optional[list[SynthRequest]]]" = queue.Queue(
            maxsize=self.instances * 4
        )
        self._workers: list[WorkerInstance] = []
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._fatal: Optional[str] = None

    @property
    def workers(self) -> list[WorkerInstance]:
        """The instances that actually loaded — read-only view for reporting."""
        return list(self._workers)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "ModelPool":
        self.stats.started_at = time.time()
        for index in range(self.instances):
            gpu = self.gpus[index % len(self.gpus)]
            worker = WorkerInstance(index, self.spec, gpu, self.python)
            self._workers.append(worker)

        # The first instance loads alone, because sixteen processes downloading
        # the same 15 GB repo simultaneously would thrash the disk and the Hub
        # rate limiter. Once it is up the repo is on local disk and the venv is
        # built, so the rest have nothing left to serialise on and load
        # concurrently: twelve Qwen3-TTS instances at fourteen seconds each cost
        # 168 s in a row against roughly 30 s overlapped, and the GPUs sat under
        # 5% busy for 74% of that window. The ladder builds a pool per rung, so
        # this is paid seven times per model, not once.
        loaded: list[WorkerInstance] = []
        first, rest = self._workers[:1], self._workers[1:]

        for worker in first:
            try:
                worker.spawn()
                worker.load(timeout=self.load_timeout)
                loaded.append(worker)
            except Exception as exc:
                log.error("%s failed to start: %s", worker.label, exc)
                worker.stop()
                # Nothing came up at all — that is a model-level failure, not
                # an instance-level one, and the remaining instances would each
                # fail the same way at the cost of a load timeout apiece.
                self._fatal = f"{type(exc).__name__}: {exc}"
                raise

        if rest:
            def bring_up(worker: WorkerInstance) -> Optional[WorkerInstance]:
                try:
                    worker.spawn()
                    worker.load(timeout=self.load_timeout)
                    return worker
                except Exception as exc:
                    log.error("%s failed to start: %s", worker.label, exc)
                    worker.stop()
                    return None

            # Capped rather than unbounded: the loads are concurrent to overlap
            # their idle time, not to run thirty-two model initialisations
            # against the same page cache at once.
            width = max(1, min(PARALLEL_LOADS, len(rest)))
            with ThreadPoolExecutor(max_workers=width,
                                    thread_name_prefix="pool-load") as pool:
                # Ordered so the pool's instance numbering stays deterministic;
                # `map` yields in submission order regardless of finish order.
                loaded.extend(w for w in pool.map(bring_up, rest) if w is not None)

        self._workers = loaded
        self.instances = len(loaded)

        for worker in self._workers:
            thread = threading.Thread(
                target=self._run, args=(worker,), name=f"pool-{worker.label}", daemon=True
            )
            thread.start()
            self._threads.append(thread)

        log.info(
            "pool for %s running with %d instance(s) across GPUs %s, batch=%d",
            self.spec.get("name"), self.instances, self.gpus, self.batch_size,
        )
        event("pool.started", model=self.spec.get("name"),
              instances=self.instances, batch=self.batch_size)
        return self

    def submit(self, requests: Sequence[SynthRequest], timeout: float = 600.0) -> None:
        """Queue a batch. Blocks when every instance is busy — that is the point."""
        if not requests:
            return
        self._queue.put(list(requests), timeout=timeout)

    def submit_all(self, requests: Sequence[SynthRequest]) -> None:
        """Split a long list into batches and queue them all."""
        for start in range(0, len(requests), self.batch_size):
            self.submit(requests[start:start + self.batch_size])

    def drain(self) -> None:
        self._queue.join()

    def close(self) -> None:
        self.drain()
        self._stop.set()
        for _ in self._workers:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        for thread in self._threads:
            thread.join(timeout=60.0)
        for worker in self._workers:
            worker.stop()
        log.info("pool for %s closed: %s", self.spec.get("name"), self.stats.summary())
        event("pool.closed", model=self.spec.get("name"),
              clips_ok=self.stats.clips_ok, clips_failed=self.stats.clips_failed,
              audio_seconds=round(self.stats.audio_seconds, 1),
              rtf=round(self.stats.realtime_factor, 2))

    def __enter__(self) -> "ModelPool":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- worker thread -----------------------------------------------------

    def _run(self, worker: WorkerInstance) -> None:
        while not self._stop.is_set():
            batch = self._queue.get()
            if batch is None:
                self._queue.task_done()
                return
            try:
                self._dispatch(worker, batch)
            except Exception:
                log.exception("pool thread for %s crashed on a batch", worker.label)
            finally:
                self._queue.task_done()

    def _dispatch(self, worker: WorkerInstance, batch: list[SynthRequest]) -> None:
        payload = {"requests": [
            {
                "clip_id": r.clip_id, "text": r.text, "language": r.language,
                "seq": r.seq, "speaker": r.speaker, "seed": r.seed,
                "ref_audio": str(r.ref_audio) if r.ref_audio else "",
                "filename": f"{r.clip_id}.flac",
            }
            for r in batch
        ]}
        timeout = _SYNTH_TIMEOUT_SEC + 30.0 * len(batch)
        try:
            response = worker.call("synth", payload, timeout=timeout)
        except Exception as exc:
            log.error("%s lost the batch (%s); restarting instance", worker.label, exc)
            self._fail_batch(batch, worker, f"instance lost: {exc}"[:400])
            self._restart(worker)
            return

        if not response.get("ok"):
            detail = response.get("error", "unknown")
            log.error("%s returned an error batch: %s", worker.label, detail)
            self._fail_batch(batch, worker, detail[:400])
            return

        self._record(response, worker)

    def _record(self, response: dict, worker: WorkerInstance) -> None:
        with self._lock:
            self.stats.batches += 1
            self.stats.synth_seconds += float(response.get("synth_sec", 0.0))
        for row in response.get("results", []):
            outcome = ClipOutcome(
                clip_id=row["clip_id"], ok=bool(row.get("ok")),
                path=Path(row["path"]) if row.get("path") else None,
                duration_sec=float(row.get("duration_sec", 0.0)),
                sample_rate=int(row.get("sample_rate", 0)),
                bytes=int(row.get("bytes", 0)),
                reason=row.get("reason", ""), detail=row.get("detail", ""),
                stage=row.get("stage", ""), elapsed_sec=float(row.get("elapsed_sec", 0.0)),
                instance=worker.index,
            )
            with self._lock:
                if outcome.ok:
                    self.stats.clips_ok += 1
                    self.stats.audio_seconds += outcome.duration_sec
                else:
                    self.stats.clips_failed += 1
                worker.clips += 1
                self.stats.per_instance[worker.index] = worker.clips
            if self.on_result is not None:
                try:
                    self.on_result(outcome)
                except Exception:
                    log.exception("on_result callback failed for %s", outcome.clip_id)

    def _fail_batch(self, batch: list[SynthRequest], worker: WorkerInstance, reason: str) -> None:
        for request in batch:
            with self._lock:
                self.stats.clips_failed += 1
            if self.on_result is not None:
                try:
                    self.on_result(ClipOutcome(
                        clip_id=request.clip_id, ok=False, reason="instance_lost",
                        detail=reason, stage="dispatch", instance=worker.index,
                    ))
                except Exception:
                    log.exception("on_result callback failed for %s", request.clip_id)

    def _restart(self, worker: WorkerInstance) -> None:
        worker.stop()
        if worker.restarts >= MAX_INSTANCE_RESTARTS:
            log.error(
                "%s exceeded %d restarts; leaving it down",
                worker.label, MAX_INSTANCE_RESTARTS,
            )
            return
        worker.restarts += 1
        with self._lock:
            self.stats.restarts += 1
        try:
            worker.spawn()
            worker.load()
            log.warning("%s restarted (%d/%d)",
                        worker.label, worker.restarts, MAX_INSTANCE_RESTARTS)
        except Exception as exc:
            log.error("%s could not be restarted: %s", worker.label, exc)
            worker.stop()

    @property
    def healthy_instances(self) -> int:
        return sum(1 for worker in self._workers if worker.alive)
