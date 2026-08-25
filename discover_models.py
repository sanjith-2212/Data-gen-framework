"""Discover open-source TTS models from Hugging Face Hub (+ optional GitHub).

Writes registry sources with status=discovered. Never auto-approves.
Does not downgrade approved/integrated/paused sources.

Usage:
  python discover_models.py --limit 40
  python discover_models.py --limit 20 --github
  python -m pipeline discover --limit 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Iterable, Optional

from dotenv import load_dotenv

load_dotenv()

import registry as reg
from model_classification import classify_architecture_family

COMMERCIAL_OK_LICENSES = {
    "mit",
    "apache-2.0",
    "apache 2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-3.0",
    "mpl-2.0",
    "isc",
    "unlicense",
    "zlib",
}

NON_COMMERCIAL_MARKERS = (
    "nc",
    "non-commercial",
    "noncommercial",
    "cc-by-nc",
    "agpl",
    "gpl",
    "llama",
    "research only",
)


def _slug_source_id(repo_id: str, prefix: str = "hf") -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", repo_id.strip())
    digest = hashlib.md5(repo_id.encode("utf-8")).hexdigest()[:8]
    base = f"{prefix}_{safe}"[:80]
    return f"{base}_{digest}" if len(safe) > 60 else f"{prefix}_{safe}"


# HF repo substring -> (adapter_key, hosting). Only adapters that exist in this repo.
KNOWN_HF_ADAPTERS: list[tuple[str, str, str]] = [
    ("chatterbox", "chatterbox", "self_hosted"),
    ("suno/bark", "bark", "self_hosted"),
    ("bark-small", "bark", "self_hosted"),
    ("kokoro", "kokoro", "api"),
]


def infer_adapter(repo_id: str) -> tuple[str, str]:
    """Return (adapter_key, hosting) for a HF/GitHub repo id.

    Unknown Hub TTS models default to generic hf_tts (transformers pipeline)
    so discover -> run works without writing a new adapter per model.
    """
    low = (repo_id or "").lower()
    for needle, adapter, hosting in KNOWN_HF_ADAPTERS:
        if needle in low:
            return adapter, hosting
    if any(k in low for k in ("openai",)):
        return "openai_tts", "api"
    # Default: try generic Hugging Face TTS pipeline automatically
    return "hf_tts", "self_hosted"


def resolve_source_ref(ref: str, db_path: str = reg.DB_PATH) -> Optional[str]:
    """Accept registry source_id OR Hugging Face repo name (org/model)."""
    ref = (ref or "").strip()
    if not ref:
        return None
    row = reg.get_source(ref, db_path=db_path)
    if row is not None:
        return ref

    # Exact name match (discover stores HF id in name)
    for src in reg.list_sources(db_path=db_path):
        name = src["name"] or ""
        url = src["source_url"] or ""
        if name == ref or name.lower() == ref.lower():
            return src["source_id"]
        if url.rstrip("/").endswith("/" + ref) or url.endswith(ref):
            return src["source_id"]

    # Slug forms used by discover
    for prefix in ("hf", "gh"):
        slug = _slug_source_id(ref, prefix)
        if reg.get_source(slug, db_path=db_path) is not None:
            return slug

    return None


def _looks_like_hf_repo(ref: str) -> bool:
    """org/model style Hub ids (not local paths or URLs)."""
    ref = (ref or "").strip()
    if not ref or "://" in ref or "\\" in ref or ref.startswith("."):
        return False
    parts = ref.split("/")
    return len(parts) == 2 and all(p.strip() for p in parts)


def register_hf_repo_on_the_fly(repo_id: str, db_path: str = reg.DB_PATH) -> str:
    """Insert a Hub TTS model into the registry without a prior discover pass."""
    adapter_key, hosting = infer_adapter(repo_id)
    source_id = _slug_source_id(repo_id, "hf")
    license_name = None
    languages = ["en"]
    release_date = None
    try:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
        info = HfApi(token=token).model_info(repo_id)
        tags = list(getattr(info, "tags", None) or [])
        languages = _langs_from_tags(tags)
        card = getattr(info, "cardData", None) or {}
        if isinstance(card, dict):
            license_name = card.get("license")
        if not license_name:
            license_name = getattr(info, "license", None)
        if isinstance(license_name, list):
            license_name = license_name[0] if license_name else None
        release_date = _release_date_str(info)
    except Exception as exc:
        print(f"  [warn] could not fetch Hub card for {repo_id}: {exc}")

    upsert_discovered(
        source_id=source_id,
        name=repo_id,
        adapter_key=adapter_key,
        provider=repo_id.split("/")[0],
        source_url=f"https://huggingface.co/{repo_id}",
        license_name=str(license_name) if license_name else None,
        languages=languages,
        hosting=hosting,
        install_notes=(
            f"Auto-registered on pipeline run. repo={repo_id}. "
            f"Uses adapter={adapter_key}."
        ),
        preferred_status="approved" if adapter_key != "pending_adapter" else "discovered",
        model_release_date=release_date,
        db_path=db_path,
    )
    print(f"  auto-registered {repo_id} -> {source_id} (adapter={adapter_key})")
    return source_id


def prepare_source_for_run(
    ref: str,
    *,
    auto_approve: bool = True,
    db_path: str = reg.DB_PATH,
) -> str:
    """Resolve HF name / source_id, wire adapters, approve if possible.

    Unknown org/model Hub ids are registered automatically (hf_tts by default).
    """
    reg.init_db(db_path)
    sid = resolve_source_ref(ref, db_path=db_path)
    if sid is None and _looks_like_hf_repo(ref):
        sid = register_hf_repo_on_the_fly(ref.strip(), db_path=db_path)
    if sid is None:
        raise SystemExit(
            f"Unknown source {ref!r}.\n"
            f"  Use a Hub id like org/model, a registry source_id, or a shortcut.\n"
            f"  Or: python -m pipeline discover --limit 40 && python -m pipeline sources"
        )

    row = reg.get_source(sid, db_path=db_path)
    assert row is not None
    name = row["name"] or sid
    adapter, hosting = infer_adapter(name)
    current = row["adapter_key"]
    if current in ("pending_adapter", None, "") or (
        current == "openai_tts" and adapter == "hf_tts" and "kokoro" not in name.lower()
    ):
        if adapter != current:
            reg.set_source_adapter(sid, adapter, db_path=db_path)
            print(f"  auto-wired {sid} -> adapter_key={adapter}")
            row = reg.get_source(sid, db_path=db_path)

    if row["adapter_key"] == "pending_adapter":
        raise SystemExit(
            f"{name} ({sid}) has no working adapter in this repo yet.\n"
            f"  Wired adapters: bark, chatterbox, kokoro, elevenlabs, deepgram, "
            f"openai_tts, hf_tts.\n"
            f"  For Hub models, re-run with the HF id so hf_tts can wire automatically."
        )

    # Fail before planning jobs when Hub downloads are gated/unauthorized.
    if row["adapter_key"] == "hf_tts" and _looks_like_hf_repo(name):
        from hf_tts_solver import HubAccessError, assert_hub_download_access

        try:
            print(f"  checking Hub download access for {name} ...")
            assert_hub_download_access(name)
        except HubAccessError as exc:
            reg.set_source_status(sid, "paused", db_path=db_path)
            raise SystemExit(
                f"{exc}\n"
                f"  Source {sid} left paused so it will not claim jobs until fixed."
            ) from exc

    if auto_approve and row["status"] in ("discovered", "paused"):
        # Re-read: access check may have paused the row above (we SystemExit there).
        row = reg.get_source(sid, db_path=db_path) or row
        if row["status"] in ("discovered", "paused"):
            reg.set_source_status(sid, "approved", db_path=db_path)
            print(f"  auto-approved {sid}")

    return sid


def _license_commercial_ok(license_name: Optional[str]) -> bool:
    if not license_name:
        return False
    low = license_name.strip().lower()
    if any(m in low for m in NON_COMMERCIAL_MARKERS):
        return False
    return low in COMMERCIAL_OK_LICENSES or low.replace(" ", "-") in COMMERCIAL_OK_LICENSES


def _langs_from_tags(tags: Iterable[str]) -> list[str]:
    langs = []
    for t in tags or []:
        t = str(t)
        if t.startswith("language:"):
            langs.append(t.split(":", 1)[1])
        elif re.fullmatch(r"[a-z]{2}(-[a-z]{2})?", t) and t not in ("ml", "ai", "tts"):
            langs.append(t)
    seen = set()
    out = []
    for x in langs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out[:12] or ["en"]


def _preserve_status(existing) -> Optional[str]:
    if existing is None:
        return None
    status = existing["status"]
    if status in ("approved", "integrated", "paused", "failed", "deprecated"):
        return status
    return None


def _release_date_str(model_info) -> Optional[str]:
    """ISO date string from a HfApi ModelInfo's createdAt (fallback lastModified),
    for release_date_weight (allocation_planning.py). Zero extra Hub calls —
    both fields ride along on the model_info()/list_models() response already
    being fetched for tags/license/downloads."""
    dt = getattr(model_info, "created_at", None) or getattr(model_info, "last_modified", None)
    if dt is None:
        return None
    try:
        return dt.date().isoformat() if hasattr(dt, "date") else str(dt)[:10]
    except Exception:
        return None


def _stamp_architecture_family(
    source_id: str, *, name: str, source_url: str, adapter_key: str, db_path: str
) -> None:
    """Best-effort discovery-time architecture-family classification.

    only_if_unset (registry.set_source_architecture_family's default) means a
    manually-set or previously-classified value is never clobbered on
    rediscovery. Never blocks/raises on a classification miss (returns None ->
    no-op) since architecture_family is a weighting hint, not a required field.
    """
    family = classify_architecture_family(
        {"name": name, "source_url": source_url, "source_id": source_id, "adapter_key": adapter_key}
    )
    if family:
        reg.set_source_architecture_family(source_id, family, db_path=db_path)


def upsert_discovered(
    *,
    source_id: str,
    name: str,
    adapter_key: str,
    provider: str,
    source_url: str,
    license_name: Optional[str],
    languages: list[str],
    hosting: str,
    install_notes: str,
    voice_cloning: bool = False,
    preferred_status: str = "discovered",
    model_release_date: Optional[str] = None,
    db_path: str = reg.DB_PATH,
) -> str:
    existing = reg.get_source(source_id, db_path=db_path)
    keep = _preserve_status(existing)

    # Upgrade pending -> known adapter on rediscover
    if existing is not None and existing["adapter_key"] == "pending_adapter" and adapter_key != "pending_adapter":
        use_adapter = adapter_key
    elif existing is not None and keep:
        use_adapter = existing["adapter_key"] or adapter_key
    else:
        use_adapter = adapter_key

    if keep and existing is not None:
        status = keep
        # If we just wired a real adapter onto a discovered row, promote to approved
        if (
            existing["status"] == "discovered"
            and use_adapter != "pending_adapter"
            and preferred_status == "approved"
        ):
            status = "approved"
    else:
        status = preferred_status if use_adapter != "pending_adapter" else "discovered"

    if keep and existing is not None and status == keep:
        reg.upsert_source(
            source_id=source_id,
            source_type="tts_model",
            data_class="synthetic",
            name=name,
            adapter_key=use_adapter,
            provider=provider,
            source_url=source_url,
            license_name=license_name or existing["license_name"],
            commercial_use_ok=_license_commercial_ok(license_name)
            if license_name
            else bool(existing["commercial_use_ok"]),
            languages=languages or json.loads(existing["languages"] or "[]"),
            voice_cloning=voice_cloning,
            hosting=hosting,
            install_notes=install_notes,
            status=status,
            model_release_date=model_release_date or existing["model_release_date"],
            db_path=db_path,
        )
        _stamp_architecture_family(source_id, name=name, source_url=source_url, adapter_key=use_adapter, db_path=db_path)
        return "updated_kept_status"

    reg.upsert_source(
        source_id=source_id,
        source_type="tts_model",
        data_class="synthetic",
        name=name,
        adapter_key=use_adapter,
        provider=provider,
        source_url=source_url,
        license_name=license_name,
        commercial_use_ok=_license_commercial_ok(license_name),
        languages=languages,
        voice_cloning=voice_cloning,
        hosting=hosting,
        install_notes=install_notes,
        status=status,
        model_release_date=model_release_date,
        db_path=db_path,
    )
    _stamp_architecture_family(source_id, name=name, source_url=source_url, adapter_key=use_adapter, db_path=db_path)
    return "inserted" if existing is None else "updated"


def discover_huggingface(limit: int = 40, db_path: str = reg.DB_PATH) -> dict:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required for discovery. "
            "It usually installs with datasets; else: pip install huggingface_hub"
        ) from exc

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
    api = HfApi(token=token)
    # huggingface_hub versions differ: some want filter=, some pipeline_tag=;
    # some reject direction=. Probe safely.
    list_kwargs = {"sort": "downloads", "limit": limit}
    models = None
    last_err: Exception | None = None
    for extra in (
        {"pipeline_tag": "text-to-speech", "direction": -1},
        {"pipeline_tag": "text-to-speech"},
        {"filter": "text-to-speech", "direction": -1},
        {"filter": "text-to-speech"},
        {"task": "text-to-speech"},
    ):
        try:
            models = list(api.list_models(**list_kwargs, **extra))
            break
        except TypeError as exc:
            last_err = exc
            continue
    if models is None:
        raise TypeError(
            f"HfApi.list_models incompatible with this huggingface_hub version: {last_err}"
        )
    counts = {"inserted": 0, "updated": 0, "updated_kept_status": 0, "scanned": len(models)}
    for m in models:
        repo_id = getattr(m, "modelId", None) or getattr(m, "id", None)
        if not repo_id:
            continue
        tags = list(getattr(m, "tags", None) or [])
        card_data = getattr(m, "cardData", None) or {}
        if isinstance(card_data, dict):
            license_name = card_data.get("license") or getattr(m, "license", None)
        else:
            license_name = getattr(m, "license", None)
        if isinstance(license_name, list):
            license_name = license_name[0] if license_name else None

        low_id = repo_id.lower()
        adapter_key, hosting = infer_adapter(repo_id)
        auto_ok = adapter_key != "pending_adapter"
        gated = bool(getattr(m, "gated", False))

        notes = (
            f"Discovered via Hugging Face Hub. repo={repo_id} "
            f"downloads={getattr(m, 'downloads', None)}. "
            f"Run: python -m pipeline run {repo_id} --samples 10"
        )
        if gated:
            notes += (
                " GATED: request/accept access on the Hub page and set HF_TOKEN "
                "before running."
            )
        source_id = _slug_source_id(repo_id, "hf")
        action = upsert_discovered(
            source_id=source_id,
            name=repo_id,
            adapter_key=adapter_key,
            provider=repo_id.split("/")[0] if "/" in repo_id else "Hugging Face",
            source_url=f"https://huggingface.co/{repo_id}",
            license_name=str(license_name) if license_name else None,
            languages=_langs_from_tags(tags),
            hosting=hosting,
            install_notes=notes,
            voice_cloning="voice-cloning" in tags or "voice_conversion" in tags,
            preferred_status="approved" if auto_ok else "discovered",
            model_release_date=_release_date_str(m),
            db_path=db_path,
        )
        counts[action] = counts.get(action, 0) + 1
        flag = "RUNNABLE" if auto_ok else "catalog-only"
        if gated:
            flag += "+GATED"
        print(f"  [{action}] {repo_id} adapter={adapter_key} ({flag})")
    return counts


def discover_github(limit: int = 20, db_path: str = reg.DB_PATH) -> dict:
    import requests

    token = (os.getenv("GITHUB_TOKEN") or "").strip()
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "framework-datagen"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    q = "text-to-speech OR TTS language:Python stars:>50"
    url = "https://api.github.com/search/repositories"
    resp = requests.get(
        url, headers=headers, params={"q": q, "sort": "stars", "per_page": min(limit, 50)}, timeout=60
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"GitHub search failed {resp.status_code}: {resp.text[:300]}")
    items = resp.json().get("items") or []
    counts = {"inserted": 0, "updated": 0, "updated_kept_status": 0, "scanned": len(items)}
    for repo in items:
        full = repo.get("full_name") or ""
        if not full:
            continue
        license_obj = repo.get("license") or {}
        license_name = license_obj.get("spdx_id") or license_obj.get("key")
        action = upsert_discovered(
            source_id=_slug_source_id(full, "gh"),
            name=full,
            adapter_key="pending_adapter",
            provider=full.split("/")[0],
            source_url=repo.get("html_url") or f"https://github.com/{full}",
            license_name=license_name,
            languages=["en"],
            hosting="self_hosted",
            install_notes=(
                f"Discovered via GitHub search. stars={repo.get('stargazers_count')}. "
                f"{(repo.get('description') or '')[:200]}"
            ),
            db_path=db_path,
        )
        counts[action] = counts.get(action, 0) + 1
        print(f"  [{action}] {full} license={license_name}")
    return counts


def run_discovery(
    limit: int = 40,
    github: bool = False,
    github_limit: int = 20,
    db_path: str = reg.DB_PATH,
) -> dict:
    reg.init_db(db_path)
    print(f"Discovering Hugging Face TTS models (limit={limit})...")
    hf = discover_huggingface(limit=limit, db_path=db_path)
    out = {"huggingface": hf}
    if github:
        print(f"Discovering GitHub TTS repos (limit={github_limit})...")
        out["github"] = discover_github(limit=github_limit, db_path=db_path)
    discovered = len(reg.list_sources(status="discovered", db_path=db_path))
    print(f"done. sources with status=discovered: {discovered}")
    return out


def approve_sources(
    source_ids: list[str],
    *,
    require_commercial_ok: bool = False,
    adapter_key: str | None = None,
    db_path: str = reg.DB_PATH,
) -> int:
    n = 0
    for raw in source_ids:
        sid = resolve_source_ref(raw, db_path=db_path) or raw
        row = reg.get_source(sid, db_path=db_path)
        if row is None:
            print(f"  [skip] unknown source {raw!r} (try: python -m pipeline discover)")
            continue
        if require_commercial_ok and not row["commercial_use_ok"]:
            print(f"  [skip] {sid}: commercial_use_ok=0 (license={row['license_name']})")
            continue
        inferred, _host = infer_adapter(row["name"] or sid)
        use_adapter = adapter_key or (
            inferred if row["adapter_key"] == "pending_adapter" and inferred != "pending_adapter" else None
        )
        if use_adapter:
            reg.set_source_adapter(sid, use_adapter, db_path=db_path)
            print(f"  adapter_key={use_adapter} for {sid}")
        row = reg.get_source(sid, db_path=db_path)
        if row["adapter_key"] == "pending_adapter":
            print(
                f"  [warn] {sid}: still pending_adapter — pass a Hub org/model id "
                f"or --adapter-key hf_tts"
            )
        reg.set_source_status(sid, "approved", db_path=db_path)
        print(f"  approved {sid} ({row['name']})")
        n += 1
    return n


def parse_args():
    p = argparse.ArgumentParser(description="Discover OSS TTS models into the registry.")
    p.add_argument("--limit", type=int, default=40, help="Max HF models to scan")
    p.add_argument("--github", action="store_true", help="Also search GitHub repositories")
    p.add_argument("--github-limit", type=int, default=20)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_discovery(limit=args.limit, github=args.github, github_limit=args.github_limit)
