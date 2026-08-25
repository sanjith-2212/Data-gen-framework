"""Generalized held-out (train/validation/test) split configuration,
parameterized over WHICH dimension is being held out: an entire model
(source), an entire provider, or an entire language — three independent axes
supporting generalization testing against an unseen model, unseen provider,
or unseen language respectively. A sample can be held out by any combination
of the three, or none.

Originally split_config.py, single-purpose for sources only — generalized
here once a second and third dimension needed the exact same pattern, rather
than copy-pasting the module twice more. split_config.py now re-exports the
source-only functions as thin wrappers for backward compatibility (existing
callers — eval_report.py, manifest.py — need no changes).

Each dimension's config file follows the same shape, e.g.
config/held_out_sources.json:
    {"train_sources": [...], "val_sources": [...], "test_sources": [...]}
config/held_out_providers.json / held_out_languages.json mirror this with
"_providers"/"_languages" in place of "_sources". A value not listed in any of
the three lists defaults to "train" (unlisted things don't leak into val/test).

This module defines no classes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Set

REPO_ROOT = Path(__file__).resolve().parent

# dimension -> (default config path, env var override, key-name plural used inside the JSON)
_DIMENSIONS = {
    "source": (REPO_ROOT / "config" / "held_out_sources.json", "HELD_OUT_SOURCES_CONFIG", "sources"),
    "provider": (REPO_ROOT / "config" / "held_out_providers.json", "HELD_OUT_PROVIDERS_CONFIG", "providers"),
    "language": (REPO_ROOT / "config" / "held_out_languages.json", "HELD_OUT_LANGUAGES_CONFIG", "languages"),
}


def held_out_config_path(dimension: str = "source") -> Path:
    default_path, env_var, _ = _DIMENSIONS[dimension]
    env = os.getenv(env_var, "").strip()
    return Path(env) if env else default_path


# path -> (mtime, parsed config). Was a plain read+json.loads on every call —
# fine for manifest.py/eval_report.py's few-times-per-build usage, but
# worker.py now calls split_for_held_out() 3x per successfully synthesized
# sample (see worker.py's post-synthesis path), so re-parsing 3 JSON files off
# disk per sample would add real per-sample I/O to the hot path. Keyed by
# mtime (not just path) so an operator editing one of these files mid-run —
# the whole point of them being operator-curated — is picked up on the very
# next sample, not stuck until process restart.
_CACHE: Dict[str, tuple] = {}


def load_held_out_config(dimension: str = "source", path: Path | None = None) -> dict:
    _, _, key_prefix = _DIMENSIONS[dimension]
    cfg_path = path or held_out_config_path(dimension)
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"held-out {dimension} config not found: {cfg_path}. "
            f"Create {cfg_path.name} or set the matching env var "
            f"({_DIMENSIONS[dimension][1]})."
        )
    cache_key = str(cfg_path)
    mtime = cfg_path.stat().st_mtime
    cached = _CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in (f"train_{key_prefix}", f"val_{key_prefix}", f"test_{key_prefix}"):
        data.setdefault(key, [])
        if not isinstance(data[key], list):
            raise ValueError(f"{key} must be a list in {cfg_path}")
    _CACHE[cache_key] = (mtime, data)
    return data


def held_out_sets(dimension: str = "source", path: Path | None = None) -> Dict[str, Set[str]]:
    _, _, key_prefix = _DIMENSIONS[dimension]
    cfg = load_held_out_config(dimension, path)
    return {
        "train": set(cfg.get(f"train_{key_prefix}") or []),
        "validation": set(cfg.get(f"val_{key_prefix}") or []),
        "test": set(cfg.get(f"test_{key_prefix}") or []),
    }


def split_for_held_out(dimension: str, value: str | None, path: Path | None = None) -> str:
    """Map a value (source_id / provider name / language_code) to
    train/validation/test for the given dimension. A missing/empty value or
    one not listed in any set defaults to "train"."""
    if not value:
        return "train"
    sets = held_out_sets(dimension, path)
    for split, members in sets.items():
        if value in members:
            return split
    return "train"
