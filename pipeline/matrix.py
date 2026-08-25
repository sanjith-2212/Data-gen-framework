"""Multi-cell dataset matrix runner for synthetic TTS experiments."""
from __future__ import annotations

import json
import os
import time
from typing import Optional, Sequence

import registry as reg
from balance_planning import parse_languages
from pipeline.runners import run_source
from transcript_planning import DATASET_VARIANTS, SHARE_MODES

DEFAULT_MATRIX_VARIANTS = ("near_silent", "normal", "hybrid")
DEFAULT_MATRIX_SHARE = (
    ("shared", 0.5),
    ("unique", 0.5),
    ("mixed", 0.5),
)


def run_dataset_matrix(
    source: str,
    *,
    samples: int = 50,
    languages: Optional[Sequence[str] | str] = None,
    variants: Sequence[str] = DEFAULT_MATRIX_VARIANTS,
    share_configs: Sequence[tuple[str, float]] = DEFAULT_MATRIX_SHARE,
    hybrid_ratio: float = 0.5,
    plan_only: bool = False,
    skip_manifest: bool = False,
    worker_id: Optional[str] = None,
    out_dir: str = "./manifests/matrix_runs",
) -> dict:
    """Run the full variant x share-mode grid for one TTS source shortcut."""
    langs = parse_languages(languages)
    os.makedirs(out_dir, exist_ok=True)
    ledger = {
        "source": source,
        "samples_per_cell": samples,
        "languages": langs,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cells": [],
    }

    for variant in variants:
        if variant not in DATASET_VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        for share_mode, share_ratio in share_configs:
            if share_mode not in SHARE_MODES:
                raise ValueError(f"unknown share_mode {share_mode!r}")
            cell_id = f"{variant}__{share_mode}__{share_ratio}"
            print(f"\n=== matrix cell: {cell_id} ===")
            cell = {
                "cell_id": cell_id,
                "dataset_variant": variant,
                "share_mode": share_mode,
                "share_ratio": share_ratio,
                "hybrid_ratio": hybrid_ratio,
                "languages": langs,
            }
            try:
                run_source(
                    source,
                    samples=samples,
                    worker_id=worker_id or f"matrix-{variant}-{share_mode}",
                    plan_only=plan_only,
                    skip_manifest=True,
                    dataset_variant=variant,
                    share_mode=share_mode,
                    share_ratio=share_ratio,
                    hybrid_ratio=hybrid_ratio,
                    languages=langs,
                )
                cell["status"] = "ok"
            except Exception as exc:
                cell["status"] = "failed"
                cell["error"] = str(exc)
                print(f"  [matrix] cell failed: {exc}")
            ledger["cells"].append(cell)

    ledger["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = os.path.join(out_dir, f"matrix_{source.replace('/', '_')}_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2, ensure_ascii=False)
    ledger["ledger_path"] = path

    if not plan_only and not skip_manifest:
        from eval_report import build_eval_report
        from manifest import build_manifests

        print("\nBuilding manifests for matrix run...")
        build_manifests(split_strategy="both")
        report = build_eval_report()
        ledger["eval_report"] = report.get("json_path")

    print(f"\nMatrix ledger -> {path}")
    return ledger
