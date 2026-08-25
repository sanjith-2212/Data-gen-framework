"""Purge per-model Hugging Face / isolated-env caches on the Jarvis VM (not S3)."""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent


def _hub_slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "--", (model_id or "").strip())


def hf_hub_cache_dir(model_id: str) -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub" / f"models--{_hub_slug(model_id)}"


def isolated_env_dir(model_id: str) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", (model_id or "").strip())[:100]
    root = Path(os.getenv("TTS_ENV_DIR") or (_REPO_ROOT / ".cache" / "envs"))
    return root / slug


def recipe_path(model_id: str) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", (model_id or "").strip())[:100]
    return _REPO_ROOT / ".cache" / "tts_recipes" / f"{slug}.py"


def purge_model_cache(
    model_id: str,
    *,
    source_id: Optional[str] = None,
    quiet: bool = False,
) -> None:
    """Remove local HF weights, isolated venv, and recipe cache for one Hub model."""
    if not model_id or "/" not in model_id:
        return
    targets = [
        hf_hub_cache_dir(model_id),
        isolated_env_dir(model_id),
        recipe_path(model_id),
    ]
    for path in targets:
        if not path.exists():
            continue
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
            if not quiet:
                print(f"  [cache-purge] removed {path}")
        except OSError as exc:
            print(f"  [cache-purge] failed {path}: {exc}")

    try:
        from hf_tts_solver import drop_resolved_backend

        drop_resolved_backend(model_id)
    except Exception:
        pass

    if source_id:
        try:
            from worker import _ADAPTER_CACHE

            stale = [key for key in list(_ADAPTER_CACHE) if key[0] == source_id]
            for key in stale:
                _ADAPTER_CACHE.pop(key, None)
        except Exception:
            pass
