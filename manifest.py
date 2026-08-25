"""Dataset manifest generation (brief §4 step 14 / §7 manifests/).

Splits are assigned deterministically:
  - hash: MD5 bucket of sample_id (reproducible random split)
  - held_out_source: operator config mapping source_id -> train/val/test
  - held_out_provider: same pattern, one level up (whole provider held out —
    unseen-provider generalization)
  - held_out_language: same pattern again, keyed on language_label (unseen-
    language generalization)

held_out_source/provider/language are independent axes — see
held_out_config.py — and not folded into "both" (which only ever meant
hash+held_out_source): they're newer/optional strategies a caller selects
explicitly, same reasoning as split_held_out_speaker being left in the schema
unused rather than silently included everywhere.

A speaker-level holdout strategy (held_out_speaker) was designed and briefly
implemented alongside this, then deliberately dropped — not needed right now.
samples.split_held_out_speaker stays in the schema (harmless, unused) in case
it comes back later.
"""
import hashlib
import json
import os
import time
from typing import Literal, Optional

from dotenv import load_dotenv
load_dotenv()

import registry as reg
import s3_writer as s3w
from held_out_config import split_for_held_out

DEFAULT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}

SplitStrategy = Literal["hash", "held_out_source", "held_out_provider", "held_out_language", "both"]


def _bucket_for_sample(sample_id: str, ratios: dict) -> str:
    h = int(hashlib.md5(sample_id.encode("utf-8")).hexdigest(), 16) % 10_000
    cumulative = 0.0
    for split, ratio in ratios.items():
        cumulative += ratio
        if h < cumulative * 10_000:
            return split
    return list(ratios.keys())[-1]


def assign_missing_splits(
    ratios: dict = DEFAULT_RATIOS,
    *,
    split_strategy: SplitStrategy = "both",
    db_path: str = reg.DB_PATH,
) -> dict:
    """Assign hash and/or held-out splits for samples missing them.

    This is the backward-compatible catch-up path — worker.py now tags
    split_held_out/_provider/_language at generation time (see its
    post-synthesis path), so this mainly matters for samples generated before
    that shipped, or after a held-out config file changes and old samples need
    reassignment.
    """
    counts = {"hash": 0, "held_out_source": 0, "held_out_provider": 0, "held_out_language": 0}
    strategies = (
        ("hash", "held_out_source") if split_strategy == "both" else (split_strategy,)
    )
    with reg.get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT sm.sample_id, sm.source_id, sm.split_hash, sm.split_held_out,
                   sm.split_held_out_provider, sm.split_held_out_language,
                   s.provider AS provider, s.adapter_key AS adapter_key,
                   json_extract(j.generation_config, '$.language_label') AS language_label
            FROM samples sm
            JOIN jobs j ON j.job_id = sm.job_id
            JOIN sources s ON s.source_id = sm.source_id
            WHERE sm.validation_status='passed'
            """
        ).fetchall()
    for row in rows:
        sample_id = row["sample_id"]
        if "hash" in strategies and not row["split_hash"]:
            split = _bucket_for_sample(sample_id, ratios)
            reg.assign_sample_split(sample_id, split, split_field="split_hash", db_path=db_path)
            counts["hash"] += 1
        if "held_out_source" in strategies and not row["split_held_out"]:
            split = split_for_held_out("source", row["source_id"])
            reg.assign_sample_split(
                sample_id, split, split_field="split_held_out", db_path=db_path
            )
            counts["held_out_source"] += 1
        if "held_out_provider" in strategies and not row["split_held_out_provider"]:
            split = split_for_held_out("provider", row["provider"] or row["adapter_key"])
            reg.assign_sample_split(
                sample_id, split, split_field="split_held_out_provider", db_path=db_path
            )
            counts["held_out_provider"] += 1
        if "held_out_language" in strategies and not row["split_held_out_language"]:
            split = split_for_held_out("language", row["language_label"])
            reg.assign_sample_split(
                sample_id, split, split_field="split_held_out_language", db_path=db_path
            )
            counts["held_out_language"] += 1
    return counts


def _manifest_line(sample_id: str, db_path: str = reg.DB_PATH) -> dict:
    row = reg.sample_with_joins(sample_id, db_path=db_path)
    gen = json.loads(row["generation_config"] or "{}")
    utterance_kind = row["utterance_kind"] or gen.get("utterance_kind", "normal")
    speech_variant = row["speech_variant"] or gen.get("speech_variant")
    language_label = gen.get("language_label") or row["language"]
    return {
        "sample_id": row["sample_id"],
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "data_class": row["data_class"],
        "label": "bonafide" if row["data_class"] == "bonafide" else "spoof",
        "transcript_id": row["transcript_id"],
        "transcript_text": row["transcript_text"],
        "language": row["language"],
        "language_label": language_label,
        "domain": row["domain"],
        "scenario": row["scenario"],
        "dataset_variant": gen.get("dataset_variant", ""),
        "transcript_share_mode": gen.get("transcript_share_mode", ""),
        "share_ratio": gen.get("share_ratio"),
        "hybrid_ratio": gen.get("hybrid_ratio"),
        "utterance_kind": utterance_kind,
        "speech_variant": speech_variant,
        "split_hash": row["split_hash"] if "split_hash" in row.keys() else row["split"],
        "split_held_out": row["split_held_out"] if "split_held_out" in row.keys() else None,
        "split_held_out_provider": row["split_held_out_provider"] if "split_held_out_provider" in row.keys() else None,
        "split_held_out_language": row["split_held_out_language"] if "split_held_out_language" in row.keys() else None,
        "s3_standardized_uri": row["s3_standardized_uri"],
        "s3_raw_uri": row["s3_raw_uri"],
        "duration": row["duration"],
        "sample_rate": row["sample_rate"],
        "quality_score": row["quality_score"],
        "license": row["license_name"],
        "commercial_use_ok": bool(row["commercial_use_ok"]),
    }


def _write_split_manifests(
    *,
    strategy: str,
    split_field: str,
    out_dir: str,
    dataset_version: str,
    upload_to_s3: bool,
    summary: dict,
    db_path: str,
) -> None:
    strategy_dir = os.path.join(out_dir, strategy)
    os.makedirs(strategy_dir, exist_ok=True)
    summary.setdefault("strategies", {})[strategy] = {"splits": {}}

    for split in ("train", "validation", "test"):
        samples = reg.list_samples(
            split=split, split_field=split_field, dataset_version=dataset_version, db_path=db_path
        )
        lines = [_manifest_line(s["sample_id"], db_path=db_path) for s in samples]
        path = os.path.join(strategy_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

        summary["strategies"][strategy]["splits"][split] = {
            "count": len(lines),
            "duration_sec": round(sum(l["duration"] or 0 for l in lines), 2),
        }
        for line in lines:
            pass  # per-strategy counts only; global aggregates computed after all strategies

        if upload_to_s3:
            try:
                key = s3w.manifest_key(f"{strategy}/{split}.jsonl", dataset_version)
                s3w.put_text(
                    key,
                    "\n".join(json.dumps(l, ensure_ascii=False) for l in lines) + "\n",
                    content_type="application/x-ndjson",
                )
            except Exception as exc:
                print(f"  [warn] S3 upload skipped for {strategy}/{split}.jsonl: {exc}")


def build_manifests(
    out_dir: str = "./manifests",
    dataset_version: str = s3w.DATASET_VERSION,
    ratios: dict = DEFAULT_RATIOS,
    upload_to_s3: bool = True,
    split_strategy: SplitStrategy = "both",
    db_path: str = reg.DB_PATH,
) -> dict:
    newly_assigned = assign_missing_splits(
        ratios, split_strategy=split_strategy, db_path=db_path
    )
    os.makedirs(out_dir, exist_ok=True)

    summary = {
        "dataset_version": dataset_version,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_strategy": split_strategy,
        "splits": {},
        "by_data_class": {"bonafide": 0, "synthetic": 0},
        "by_source": {},
        "by_dataset_variant": {},
        "by_transcript_share_mode": {},
        "by_language": {},
        "by_utterance_kind": {},
        "total_duration_sec": 0.0,
        "newly_assigned_splits": newly_assigned,
    }

    strategies = []
    if split_strategy in ("hash", "both"):
        strategies.append(("hash", "split_hash"))
    if split_strategy in ("held_out_source", "both"):
        strategies.append(("held_out_source", "split_held_out"))
    if split_strategy == "held_out_provider":
        strategies.append(("held_out_provider", "split_held_out_provider"))
    if split_strategy == "held_out_language":
        strategies.append(("held_out_language", "split_held_out_language"))

    for name, field in strategies:
        _write_split_manifests(
            strategy=name,
            split_field=field,
            out_dir=out_dir,
            dataset_version=dataset_version,
            upload_to_s3=upload_to_s3,
            summary=summary,
            db_path=db_path,
        )

    # Recompute global aggregates once (avoid double-counting across strategies).
    summary["by_data_class"] = {"bonafide": 0, "synthetic": 0}
    summary["by_source"] = {}
    summary["by_dataset_variant"] = {}
    summary["by_transcript_share_mode"] = {}
    summary["by_language"] = {}
    summary["by_utterance_kind"] = {}
    summary["total_duration_sec"] = 0.0
    seen_ids: set[str] = set()
    rows = reg.list_samples(dataset_version=dataset_version, db_path=db_path)
    for row in rows:
        sid = row["sample_id"]
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        line = _manifest_line(sid, db_path=db_path)
        summary["by_data_class"][line["data_class"]] = (
            summary["by_data_class"].get(line["data_class"], 0) + 1
        )
        summary["by_source"][line["source_id"]] = summary["by_source"].get(line["source_id"], 0) + 1
        variant = line.get("dataset_variant") or "unknown"
        summary["by_dataset_variant"][variant] = summary["by_dataset_variant"].get(variant, 0) + 1
        share = line.get("transcript_share_mode") or "unknown"
        summary["by_transcript_share_mode"][share] = summary["by_transcript_share_mode"].get(share, 0) + 1
        lang = line.get("language_label") or line.get("language") or "unknown"
        summary["by_language"][lang] = summary["by_language"].get(lang, 0) + 1
        kind = line.get("utterance_kind") or "normal"
        summary["by_utterance_kind"][kind] = summary["by_utterance_kind"].get(kind, 0) + 1
        summary["total_duration_sec"] += line["duration"] or 0

    summary["total_duration_sec"] = round(summary["total_duration_sec"], 2)
    summary_path = os.path.join(out_dir, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if upload_to_s3:
        try:
            s3w.put_json(s3w.manifest_key("dataset_summary.json", dataset_version), summary)
        except Exception as exc:
            print(f"  [warn] S3 upload skipped for dataset_summary.json: {exc}")

    return summary


if __name__ == "__main__":
    summary = build_manifests()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
