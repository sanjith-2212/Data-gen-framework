"""A local, GPU-hosted LLM for the solver's recipe-writing tier.

Why this exists. Sixty-odd of the eighty-four models in the sheet cannot be
loaded by `transformers.pipeline` or the `Auto*` classes — they are separate
upstream projects (CosyVoice, F5-TTS, GPT-SoVITS, Piper, …) each with its own
API. `hf_tts_solver`'s last tier handles that by reading a repo's README and
asking an LLM to write a `load`/`synthesize` recipe, which is then cached and
reused forever. That tier needs a working LLM, and on this machine there isn't
one: the `.env` Anthropic key returns 401, and `SCRIPT_LLM_BASE_URL` points at
an Ollama host that does not answer.

There are two idle 96 GB GPUs and vLLM is installed anyway, because the
allocation sheet asks for it. So the LLM is hosted here: `LocalLLMServer` starts
`vllm serve` on one GPU, waits for `/health`, hands out an OpenAI-compatible
base URL, and shuts it down afterwards. Recipe authoring is a one-off — once a
recipe is cached, generation never needs the LLM again — so the server is scoped
to the `resolve` command and torn down before any real generation starts,
leaving both GPUs free.

The default model is a coder MoE: 30 B total parameters but ~3 B active, so it
answers quickly while still being competent at "read this README and write the
five lines of Python that call it". FP8 first because it halves both the
download and the VRAM; bf16 is the fallback if the FP8 repo is unavailable.

Classes:
    LocalLLMServer: context manager owning the `vllm serve` subprocess.

Functions:
    server_env: the SCRIPT_LLM_* environment that points a worker at a base URL.
"""
from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import urllib.error
import urllib.request

from axory.config import settings
from axory.logging_setup import get_logger

log = get_logger("axory.solver_llm")

# Served under a fixed alias so the recipe prompt never has to know which
# checkpoint actually loaded.
SERVED_NAME = "axory-coder"

# Tried in order. FP8 is ~31 GB on disk against ~61 GB for bf16, and this box
# has 250 GB of disk total shared with the audio staging area.
DEFAULT_MODELS = (
    "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
)


def _free_port(preferred: int = 8471) -> int:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _pgid_file() -> Path:
    return settings.work_dir / "solver_llm.pgid"


def reap_previous_server() -> int:
    """Kill a solver LLM left behind by a previous, uncleanly-ended run.

    `_stop` kills the whole process group, which is enough for every exit that
    runs Python. It is not enough for SIGKILL or a power cut, and the leftover
    is not merely untidy: vLLM's engine reserves 85% of the GPU up front, so an
    83 GB ghost makes the next run's model load fail with an OOM that points
    nowhere near the real cause. Killing the api_server alone does not help —
    `VLLM::EngineCore` is reparented to init and keeps the allocation — which
    is why the group id is what gets recorded.

    Returns the number of groups killed, so the caller can say so in the log.
    """
    path = _pgid_file()
    try:
        pgid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0
    killed = 0
    try:
        os.killpg(pgid, signal.SIGKILL)
        killed = 1
        log.warning("killed orphaned solver LLM process group %d from a previous run",
                    pgid)
    except (ProcessLookupError, PermissionError):
        pass  # already gone, or belongs to another user: nothing to reap
    path.unlink(missing_ok=True)
    return killed


def server_env(base_url: str, model: str = SERVED_NAME) -> dict[str, str]:
    """Environment variables that make `llm_client` talk to this server."""
    return {
        "SCRIPT_LLM": "openai_compat",
        "SCRIPT_LLM_BASE_URL": base_url,
        "SCRIPT_MODEL": model,
        # A local server wants no auth, and leaving HF_TOKEN to be picked up as
        # a bearer token (llm_client's third fallback) makes vLLM reject the
        # request when it was started with --api-key unset.
        "SCRIPT_LLM_API_KEY": "local",
    }


class LocalLLMServer:
    """`vllm serve` on one GPU, as a context manager.

    Entering blocks until the server answers `/health` or `startup_timeout`
    elapses; exiting terminates the process group. Use it around the whole
    resolve pass rather than per model — startup is a minute or two, dominated
    by weight loading, and paying that per model would dwarf the actual work.
    """

    def __init__(
        self,
        *,
        models: tuple[str, ...] = DEFAULT_MODELS,
        gpu: int = 1,
        port: int | None = None,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 32768,
        startup_timeout: float = 1800.0,
    ) -> None:
        self.models = models
        self.gpu = gpu
        self.port = port or _free_port()
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.startup_timeout = startup_timeout
        self.model: str = ""
        self.process: subprocess.Popen | None = None
        self.log_path: Path = settings.log_dir / "solver-llm.log"

    # -- properties --------------------------------------------------------

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "LocalLLMServer":
        reap_previous_server()
        last_error = ""
        for model in self.models:
            try:
                self._start(model)
                self.model = model
                return self
            except Exception as exc:
                last_error = f"{model}: {type(exc).__name__}: {exc}"
                log.warning("solver LLM %s did not come up (%s)", model, exc)
                self._stop()
        raise RuntimeError(f"no solver LLM could be started. Last error: {last_error}")

    def __exit__(self, *exc_info) -> None:
        self._stop()

    # -- internals ---------------------------------------------------------

    def _start(self, model: str) -> None:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        # vLLM's own progress goes to a file, not our structured log: it is
        # thousands of lines of weight-loading progress bars and would bury
        # every resolve message.
        environment.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        if settings.hf_token:
            environment.setdefault("HF_TOKEN", settings.hf_token)
        # vLLM shells out to `ninja` when it JIT-compiles kernels, and finds it
        # on PATH rather than through the interpreter. When axory is launched by
        # absolute path (`.venv/bin/python -m axory.cli`) the venv's bin
        # directory is not on PATH, so the ninja pip package is installed and
        # invisible at the same time — a FileNotFoundError three frames deep in
        # the engine core.
        bin_dir = str(Path(sys.executable).parent)
        environment["PATH"] = os.pathsep.join(
            [bin_dir, environment.get("PATH", "")]
        ).strip(os.pathsep)

        command = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model,
            "--served-model-name", SERVED_NAME,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-model-len", str(self.max_model_len),
            # One request at a time is all the resolve loop issues; a large
            # scheduler queue just reserves KV cache we could give to weights.
            "--max-num-seqs", "8",
            # Per-request logging is one line per token batch; the resolve pass
            # issues a handful of long completions and the noise buries the
            # startup errors that actually need reading.
            "--no-enable-log-requests",
        ]
        log.info("starting solver LLM %s on GPU %d, port %d (log: %s)",
                 model, self.gpu, self.port, self.log_path)

        handle = self.log_path.open("a", encoding="utf-8")
        handle.write(f"\n===== {model} on GPU {self.gpu}, port {self.port} =====\n")
        handle.flush()
        self.process = subprocess.Popen(
            command, env=environment, stdout=handle, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # start_new_session makes the child a group leader, so its pid is the
        # group id. Recorded before waiting for /health: a startup that hangs
        # and gets killed from outside is exactly the case this exists for.
        _pgid_file().parent.mkdir(parents=True, exist_ok=True)
        _pgid_file().write_text(str(self.process.pid), encoding="utf-8")
        self._wait_ready(model)

    def _wait_ready(self, model: str) -> None:
        assert self.process is not None
        health = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                tail = self._log_tail()
                raise RuntimeError(
                    f"vllm serve exited with code {self.process.returncode}. {tail}"
                )
            try:
                with urllib.request.urlopen(health, timeout=5) as response:
                    if response.status == 200:
                        elapsed = self.startup_timeout - (deadline - time.time())
                        log.info("solver LLM %s ready in %.0fs at %s",
                                 model, elapsed, self.base_url)
                        return
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            time.sleep(5)
        raise TimeoutError(
            f"vllm serve did not answer /health within {self.startup_timeout:.0f}s. "
            f"{self._log_tail()}"
        )

    def _log_tail(self, lines: int = 25) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return f"(see {self.log_path})"
        return "Last lines:\n" + "\n".join(text.splitlines()[-lines:])

    def _stop(self) -> None:
        process = self.process
        self.process = None
        _pgid_file().unlink(missing_ok=True)
        if process is None or process.poll() is not None:
            return
        log.info("stopping solver LLM (pid %d)", process.pid)
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            log.warning("solver LLM ignored SIGTERM; killing")
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            process.wait(timeout=30)

    # -- housekeeping ------------------------------------------------------

    def evict_weights(self) -> float:
        """Delete the served checkpoint from the Hub cache. Returns GB freed.

        The coder model is 30-60 GB and is useless once recipes are cached; on a
        250 GB disk that is a meaningful fraction of the staging budget.
        """
        if not self.model:
            return 0.0
        cache = Path(
            os.getenv("HF_HOME")
            or Path.home() / ".cache" / "huggingface"
        )
        folder = cache / "hub" / ("models--" + self.model.replace("/", "--"))
        if not folder.is_dir():
            return 0.0
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        shutil.rmtree(folder, ignore_errors=True)
        gigabytes = size / 1e9
        log.info("evicted solver LLM weights %s (%.1f GB)", folder, gigabytes)
        return gigabytes
