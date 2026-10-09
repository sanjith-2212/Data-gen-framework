"""Verbose, greppable logging for long unattended runs.

The operator's explicit requirement: "the logs must be very verbose btw so that
looking back is easy". So every line carries an ISO-8601 UTC timestamp, level,
logger name, PID, and thread — a run spans many worker processes and threads,
and after the fact you need to be able to tell which one emitted a line.

Two sinks: a rotating human-readable file per run, and a JSONL event stream for
machine analysis. `event()` writes to both, so a post-mortem can either grep the
text log or load the JSONL into pandas without the two disagreeing.

Global variables:
    _CONFIGURED: Guards against duplicate handler installation when several
        entry points call setup_logging() in one process.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from axory.config import settings

_CONFIGURED = False
_JSONL_PATH: Optional[Path] = None
_JSONL_LOCK = threading.Lock()

_FMT = (
    "%(asctime)s.%(msecs)03dZ %(levelname)-7s "
    "pid=%(process)-6d thr=%(threadName)-18s %(name)-28s | %(message)s"
)
_DATEFMT = "%Y-%m-%dT%H:%M:%S"


class _UTCFormatter(logging.Formatter):
    converter = time.gmtime


def setup_logging(run_name: str = "axory", level: str = "") -> Path:
    """Install handlers and return the path of the human-readable log file.

    Safe to call more than once; only the first call installs handlers.
    """
    global _CONFIGURED, _JSONL_PATH
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    text_path = settings.log_dir / f"{run_name}_{stamp}.log"
    _JSONL_PATH = settings.log_dir / f"{run_name}_{stamp}.events.jsonl"

    if _CONFIGURED:
        return text_path

    resolved = (level or os.getenv("AXORY_LOG_LEVEL") or "DEBUG").upper()
    root = logging.getLogger()
    root.setLevel(resolved)

    formatter = _UTCFormatter(_FMT, datefmt=_DATEFMT)

    # 256 MB per file, 20 back-ups: a multi-day run at DEBUG produces a lot,
    # and silently losing the early hours is exactly what breaks a post-mortem.
    file_handler = logging.handlers.RotatingFileHandler(
        text_path, maxBytes=256 * 1024 * 1024, backupCount=20, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(resolved)
    root.addHandler(file_handler)

    # The file keeps everything, as the operator asked. The terminal gets a
    # compact INFO feed: a DEBUG console on a multi-day run scrolls the summary
    # you actually wanted off the screen, and the detail is in the file anyway.
    console_level = (
        level or os.getenv("AXORY_CONSOLE_LOG_LEVEL") or "INFO"
    ).upper()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(_UTCFormatter("%(asctime)s %(levelname)-7s %(message)s",
                                      datefmt="%H:%M:%S"))
    stream.setLevel(console_level)
    root.addHandler(stream)

    # These libraries are extraordinarily chatty at DEBUG and would bury our
    # own lines; they stay at WARNING unless explicitly turned up.
    for noisy in (
        "botocore", "boto3", "urllib3", "s3transfer", "filelock",
        "huggingface_hub", "datasets", "fsspec", "matplotlib", "numba",
        "httpx", "httpcore", "requests", "asyncio", "PIL", "torio", "numexpr",
        "azure", "aiohttp",
    ):
        logging.getLogger(noisy).setLevel(
            os.getenv("AXORY_LIB_LOG_LEVEL", "WARNING").upper()
        )

    _CONFIGURED = True
    logging.getLogger("axory.logging").info(
        "logging initialised level=%s text=%s events=%s", resolved, text_path, _JSONL_PATH
    )
    return text_path


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def event(kind: str, **fields: Any) -> None:
    """Emit one structured event to the JSONL stream and the text log.

    `kind` is a stable dotted slug (e.g. "clip.accepted", "model.skipped") so
    later analysis can filter without regex-matching prose.
    """
    payload = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": kind,
        "pid": os.getpid(),
        "thread": threading.current_thread().name,
        **fields,
    }
    if _JSONL_PATH is not None:
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with _JSONL_LOCK:
            try:
                with open(_JSONL_PATH, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                # A full disk must not take the run down through the logger of
                # all things — the disk guard handles that; here we degrade.
                pass
    logging.getLogger("axory.event").debug(
        "%s %s", kind, " ".join(f"{k}={v}" for k, v in fields.items())
    )
