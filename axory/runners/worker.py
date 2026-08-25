"""The child process that owns one loaded model instance.

Every model instance runs here, in its own process, for three reasons that all
showed up the hard way in the previous pipeline: TTS repos have mutually
incompatible dependencies and cannot share an interpreter; a segfault in a
`trust_remote_code` model must not take the orchestrator down with it; and a
model that wedges has to be killable, which a thread is not.

The protocol is one JSON object per line on stdin, one per line on stdout. It is
deliberately dull — no pickling, no shared memory — because the parent may be
running a different Python and a different NumPy from the child.

The child does the whole per-clip chain: synthesize, clean up, validate, and
encode to FLAC in the staging directory. Returning finished files rather than
raw audio keeps the audio off the pipe, spreads the encode cost across every
instance instead of serialising it in the parent, and means a clip that survives
this far is already exactly what gets uploaded.

Anything the child prints to stderr is forwarded to the parent's log; stdout is
reserved for the protocol, so a stray `print` in a third-party model cannot
corrupt it.

Global variables:
    PROTOCOL_VERSION: bumped if the message shape ever changes.
"""
from __future__ import annotations

import builtins
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

PROTOCOL_VERSION = 1

# stdout is the protocol channel. Third-party model code prints progress bars
# and banners with abandon, so the real stdout is captured immediately and
# replaced with stderr before any model is imported.
_PROTOCOL_OUT = sys.stdout
sys.stdout = sys.stderr

# stdin is the command channel, and it is moved off file descriptor 0 so that
# fd 0 can be pointed at /dev/null for every child process. Model code and
# generated recipes shell out — `unzip`, `pip`, `git` — and a child that asks a
# question on an inherited fd 0 blocks on the protocol pipe until the load
# timeout an hour later. Resolve pass 3 lost seventeen minutes to one `unzip`
# waiting for "replace resource/...? [y]es". EOF makes it fail instead.
try:
    _PROTOCOL_IN = os.fdopen(os.dup(0), "r", encoding="utf-8", errors="replace")
    _DEVNULL_FD = os.open(os.devnull, os.O_RDONLY)
    os.dup2(_DEVNULL_FD, 0)
    os.close(_DEVNULL_FD)
    sys.stdin = _PROTOCOL_IN
except OSError:
    # No usable stdin; the read loop sees EOF and exits, which is correct.
    pass

# Prompts that mean "may I execute code from this repo?". Answered yes: the
# whole catalog is `trust_remote_code` models, the solver already passes that
# flag on the paths it controls, and a generated recipe that forgot to would
# otherwise stall.
_TRUST_PROMPT = ("custom code", "trust_remote_code", "run the custom")


def _no_interactive_input(prompt: object = "") -> str:
    """Stand in for `input()`, which in this process would eat the protocol.

    stdin is the command channel. A library that calls `input()` — transformers
    does, when a repo carries custom code and nobody passed
    `trust_remote_code` — blocks for its timeout and then consumes a line of
    JSON meant for `main()`, desynchronising the parent for the rest of the
    run. Nothing here can answer a question anyway, so the prompt is resolved
    without ever touching the pipe.
    """
    text = str(prompt).lower()
    if any(marker in text for marker in _TRUST_PROMPT):
        return "y"
    raise EOFError("axory worker is non-interactive; stdin is the protocol channel")


builtins.input = _no_interactive_input


def disable_broken_cpu_convolution() -> None:
    """Turn off oneDNN, whose convolution kernels SIGFPE on this machine.

    `torch.nn.Conv1d` with 128 or more channels dies instantly with a divide
    error inside `libtorch_cpu.so` on this host — an AMD EPYC 9555 (Zen 5) —
    for every oneDNN ISA from AVX2 upwards; only the SSE4.1 path survives, and
    it is half the speed of not using oneDNN at all. It is a CPU-dispatch bug
    in the shipped torch build, not something a model can avoid: a vocoder that
    happens to run its final upsampling on CPU takes the whole worker down with
    a signal, which the pool can only read as a crash.

    Disabling oneDNN falls back to ATen's own vectorized convolutions, which
    are correct and, here, faster. Nothing in the throughput path is affected —
    models generate on GPU, and the per-clip encode is soundfile, not torch.
    """
    try:
        import torch
    except ImportError:
        return
    torch.backends.mkldnn.enabled = False


def _emit(payload: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    _PROTOCOL_OUT.flush()


def _log(message: str) -> None:
    sys.stderr.write(f"[worker {os.getpid()}] {message}\n")
    sys.stderr.flush()


class _Session:
    """Holds the loaded backend and the per-clip processing chain."""

    def __init__(self) -> None:
        self.backend: Any = None
        self.spec: dict = {}
        self.staging: Optional[Path] = None
        self.clips = 0
        self.failures = 0

    # -- load --------------------------------------------------------------

    def load(self, spec: dict) -> dict:
        from axory import recipes
        from axory.runners.registry import build_backend

        self.spec = spec
        self.staging = Path(spec["staging_dir"])
        self.staging.mkdir(parents=True, exist_ok=True)
        # Last line of defence for the curated recipes. The parent syncs them
        # into `.cache/tts_recipes/` before it spawns anything, but the solver
        # unlinks recipes it cannot load and the cache is shared by every
        # worker in the run, so "present an hour ago" is not "present now" —
        # and a missing one is invisible: the solver simply falls through to
        # the LLM tier and writes a first draft over the top of a reviewed
        # file's job. Restoring here, in the process that is about to look,
        # closes that window. It costs a few file comparisons.
        for restored in recipes.sync_once():
            _log(f"restored curated recipe {restored} before load")
        # After the backend module is importable but before any model runs, so
        # torch is imported once rather than at worker startup.
        disable_broken_cpu_convolution()

        started = time.time()
        self.backend = build_backend(spec)
        self.backend.load()
        info = self.backend.info
        return {
            "ok": True,
            "load_sec": round(time.time() - started, 2),
            "info": {
                "name": info.name, "engine": info.engine, "repo_id": info.repo_id,
                "sample_rate": info.sample_rate, "supports_batch": info.supports_batch,
                "supports_cloning": info.supports_cloning, "max_batch": info.max_batch,
                "device": info.device, "extra": info.extra,
            },
        }

    # -- synthesis ---------------------------------------------------------

    def synthesize(self, payload: dict) -> dict:
        from axory import audio
        from axory.runners.base import SynthRequest

        requests = [
            SynthRequest(
                clip_id=item["clip_id"], text=item["text"], language=item["language"],
                seq=int(item.get("seq", 0)),
                ref_audio=Path(item["ref_audio"]) if item.get("ref_audio") else None,
                speaker=item.get("speaker", "default"), seed=int(item.get("seed", 0)),
            )
            for item in payload["requests"]
        ]
        started = time.time()
        results = self.backend.synthesize(requests)
        synth_sec = time.time() - started

        by_id = {item["clip_id"]: item for item in payload["requests"]}
        out: list[dict] = []
        for result in results:
            item = by_id.get(result.clip_id, {})
            record: dict[str, Any] = {
                "clip_id": result.clip_id,
                "elapsed_sec": round(result.elapsed_sec, 3),
            }
            if not result.ok:
                record.update(ok=False, stage="synthesize",
                              reason="synthesis_failed", detail=result.error[:400])
                self.failures += 1
                out.append(record)
                continue
            try:
                samples, rate = audio.prepare(result.samples, result.sample_rate)
                verdict = audio.validate(samples, rate, text=item.get("text", ""))
                filename = item.get("filename") or f"{result.clip_id}.flac"
                path = self.staging / filename  # type: ignore[operator]
                size = audio.write_flac(samples, rate, path)
                record.update(
                    ok=verdict.ok, stage="validate" if not verdict.ok else "done",
                    path=str(path), bytes=size, sample_rate=rate,
                    duration_sec=round(samples.size / float(rate or 1), 3),
                    reason="" if verdict.ok else verdict.reason,
                    detail="" if verdict.ok else verdict.detail,
                )
                self.clips += 1
                if not verdict.ok:
                    self.failures += 1
            except Exception as exc:
                record.update(
                    ok=False, stage="encode", reason=audio.REJECT_WRITE_FAILED,
                    detail=f"{type(exc).__name__}: {exc}"[:400],
                )
                self.failures += 1
            out.append(record)

        return {
            "ok": True,
            "results": out,
            "synth_sec": round(synth_sec, 3),
            "batch": len(requests),
        }

    def close(self) -> dict:
        if self.backend is not None:
            try:
                self.backend.close()
            except Exception as exc:
                _log(f"close failed: {exc}")
            self.backend = None
        return {"ok": True, "clips": self.clips, "failures": self.failures}


def main() -> int:
    session = _Session()
    _emit({"op": "hello", "pid": os.getpid(), "protocol": PROTOCOL_VERSION,
           "python": sys.version.split()[0]})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"ok": False, "op": "?", "error": f"bad json: {exc}"})
            continue

        op = message.get("op", "")
        request_id = message.get("id")
        try:
            if op == "load":
                response = session.load(message["spec"])
            elif op == "synth":
                response = session.synthesize(message)
            elif op == "ping":
                response = {"ok": True, "clips": session.clips}
            elif op == "close":
                response = session.close()
                response["op"] = op
                response["id"] = request_id
                _emit(response)
                return 0
            else:
                response = {"ok": False, "error": f"unknown op {op!r}"}
        except Exception as exc:
            # A failed op must answer, or the parent blocks until its timeout;
            # a silent child is far harder to debug than a reported error.
            detail = f"{type(exc).__name__}: {exc}"
            _log(f"op {op} failed: {detail}\n{traceback.format_exc()}")
            response = {"ok": False, "error": detail[:600],
                        "traceback": traceback.format_exc()[-2000:]}
        response["op"] = op
        response["id"] = request_id
        _emit(response)

    return 0


if __name__ == "__main__":
    sys.exit(main())
