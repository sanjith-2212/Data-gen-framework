"""Evaluation coverage report across dataset variants, share modes, and splits."""
from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import registry as reg
from split_config import held_out_source_sets, load_held_out_config


def _cell_key(parts: Dict[str, str]) -> str:
    return "|".join(f"{k}={v}" for k, v in sorted(parts.items()))


def _iter_manifest_rows(manifest_dir: str = "./manifests") -> List[dict]:
    rows: List[dict] = []
    root = Path(manifest_dir)
    if not root.is_dir():
        return rows
    for jsonl in sorted(root.rglob("*.jsonl")):
        strategy = jsonl.parent.name if jsonl.parent.name in ("hash", "held_out_source") else "legacy"
        split = jsonl.stem
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            obj["_manifest_strategy"] = strategy
            obj["_manifest_split"] = split
            rows.append(obj)
    return rows


def _rows_from_db(db_path: str = reg.DB_PATH, dataset_version: Optional[str] = None) -> List[dict]:
    import json as _json

    out: List[dict] = []
    query = """
        SELECT sm.*, t.language, t.utterance_kind, j.generation_config, s.source_id
        FROM samples sm
        JOIN transcripts t ON t.transcript_id = sm.transcript_id
        JOIN jobs j ON j.job_id = sm.job_id
        JOIN sources s ON s.source_id = sm.source_id
        WHERE sm.validation_status='passed'
    """
    params: list = []
    if dataset_version:
        # Without this, every dataset_version ever generated into pipeline.db
        # gets pooled into one eval report — the same gap manifest.py and
        # dataset_validate.py had.
        query += (
            " AND (json_extract(j.generation_config, '$.base_dataset_version') = ? "
            "OR json_extract(j.generation_config, '$.dataset_version') = ?)"
        )
        params.extend([dataset_version, dataset_version])
    with reg.get_conn(db_path) as conn:
        samples = conn.execute(query, params).fetchall()
    for row in samples:
        gen = _json.loads(row["generation_config"] or "{}")
        for strategy, field in (("hash", "split_hash"), ("held_out_source", "split_held_out")):
            split_val = row[field] if field in row.keys() else row["split"]
            if not split_val:
                continue
            out.append({
                "sample_id": row["sample_id"],
                "source_id": row["source_id"],
                "data_class": row["data_class"],
                "dataset_variant": gen.get("dataset_variant", ""),
                "transcript_share_mode": gen.get("transcript_share_mode", ""),
                "language_label": gen.get("language_label") or row["language"],
                "utterance_kind": row["utterance_kind"] or gen.get("utterance_kind", "normal"),
                "_manifest_strategy": strategy,
                "_manifest_split": split_val,
            })
    return out


def build_eval_report(
    *,
    manifest_dir: str = "./manifests",
    out_dir: str = "./manifests/eval_reports",
    db_path: str = reg.DB_PATH,
    imbalance_threshold: float = 0.35,
    dataset_version: Optional[str] = None,
) -> dict:
    """Build JSON + CSV matrix of sample counts per experimental cell.

    dataset_version, when given, scopes the DB-fallback path to that version
    only. It does NOT scope _iter_manifest_rows — local manifests/ output
    isn't segregated by dataset_version on disk, so a stale manifests/ dir
    left over from a different version's build_manifests() run would still
    get picked up here; rebuild manifests for the version you're evaluating
    immediately before running this.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = _iter_manifest_rows(manifest_dir)
    if not rows:
        rows = _rows_from_db(db_path, dataset_version=dataset_version)

    matrix: Dict[str, dict] = defaultdict(lambda: {"count": 0, "sample_ids": []})
    warnings: List[str] = []

    for row in rows:
        cell = {
            "split_strategy": row.get("_manifest_strategy", "unknown"),
            "split": row.get("_manifest_split", "unknown"),
            "dataset_variant": row.get("dataset_variant") or "unknown",
            "transcript_share_mode": row.get("transcript_share_mode") or "unknown",
            "language": row.get("language_label") or row.get("language") or "unknown",
            "data_class": row.get("data_class") or "unknown",
        }
        key = _cell_key(cell)
        matrix[key]["count"] += 1
        if len(matrix[key]["sample_ids"]) < 5:
            matrix[key]["sample_ids"].append(row.get("sample_id"))

    # Sanity: held-out test sources should not dominate hash-train cells
    try:
        held = held_out_source_sets()
        test_sources = held.get("test", set())
        hash_train_sources = {
            r["source_id"]
            for r in rows
            if r.get("_manifest_strategy") == "hash" and r.get("_manifest_split") == "train"
        }
        leaked = test_sources & hash_train_sources
        if leaked:
            warnings.append(
                f"held-out test sources also appear in hash-train: {sorted(leaked)}"
            )
    except FileNotFoundError as exc:
        warnings.append(str(exc))

    # Language imbalance within each variant/share combo
    lang_groups: Dict[tuple, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        gkey = (
            row.get("_manifest_strategy"),
            row.get("dataset_variant") or "unknown",
            row.get("transcript_share_mode") or "unknown",
        )
        lang = row.get("language_label") or row.get("language") or "unknown"
        lang_groups[gkey][lang] += 1
    for gkey, langs in lang_groups.items():
        total = sum(langs.values())
        if total < 2 or len(langs) < 2:
            continue
        max_share = max(langs.values()) / total
        if max_share > (0.5 + imbalance_threshold):
            warnings.append(
                f"language imbalance {gkey}: {dict(langs)} (max share {max_share:.2f})"
            )

    # Near-silent QC failure rate from jobs
    with reg.get_conn(db_path) as conn:
        ns_failed = conn.execute(
            """
            SELECT COUNT(*) AS n FROM jobs j
            JOIN transcripts t ON t.transcript_id = j.transcript_id
            WHERE t.utterance_kind='near_silent' AND j.status='quarantined'
            """
        ).fetchone()["n"]
        ns_total = conn.execute(
            """
            SELECT COUNT(*) AS n FROM jobs j
            JOIN transcripts t ON t.transcript_id = j.transcript_id
            WHERE t.utterance_kind='near_silent'
            """
        ).fetchone()["n"]
    if ns_total and ns_failed / ns_total > 0.25:
        warnings.append(
            f"near_silent quarantine rate high: {ns_failed}/{ns_total} "
            f"({ns_failed / ns_total:.1%})"
        )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_samples": len(rows),
        "cells": {k: {"count": v["count"]} for k, v in sorted(matrix.items())},
        "warnings": warnings,
        "held_out_config": None,
    }
    try:
        report["held_out_config"] = load_held_out_config()
    except FileNotFoundError:
        pass

    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    json_path = os.path.join(out_dir, f"eval_report_{ts}.json")
    csv_path = os.path.join(out_dir, f"eval_report_{ts}.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split_strategy", "split", "dataset_variant", "transcript_share_mode",
            "language", "data_class", "count",
        ])
        for key, val in sorted(matrix.items()):
            parts = dict(p.split("=", 1) for p in key.split("|"))
            writer.writerow([
                parts.get("split_strategy", ""),
                parts.get("split", ""),
                parts.get("dataset_variant", ""),
                parts.get("transcript_share_mode", ""),
                parts.get("language", ""),
                parts.get("data_class", ""),
                val["count"],
            ])

    report["json_path"] = json_path
    report["csv_path"] = csv_path
    return report


if __name__ == "__main__":
    print(json.dumps(build_eval_report(), indent=2, ensure_ascii=False))
