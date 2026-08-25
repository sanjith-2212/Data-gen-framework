"""Backward-compatible wrapper for the source-only held-out split — the real,
generalized (source/provider/language) implementation now lives in
held_out_config.py. Kept as thin pass-throughs so existing callers
(eval_report.py, manifest.py) need no changes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Set

from held_out_config import (
    held_out_config_path as _held_out_config_path,
    held_out_sets as _held_out_sets,
    load_held_out_config as _load_held_out_config,
    split_for_held_out as _split_for_held_out,
)

DEFAULT_HELD_OUT_PATH = Path(__file__).resolve().parent / "config" / "held_out_sources.json"


def held_out_config_path() -> Path:
    return _held_out_config_path("source")


def load_held_out_config(path: Path | None = None) -> dict:
    return _load_held_out_config("source", path)


def held_out_source_sets(path: Path | None = None) -> Dict[str, Set[str]]:
    return _held_out_sets("source", path)


def split_for_held_out_source(source_id: str, path: Path | None = None) -> str:
    """Map a registry source_id to train/validation/test."""
    return _split_for_held_out("source", source_id, path)
