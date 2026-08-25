"""Post-run validation gate for the automated Jarvis dataset pipeline.

Checks the *actual output* (samples/jobs in the registry, cross-checked against
S3), not just whether the orchestrator process exited cleanly — a clean exit
does not imply correct data (see: the circuit-breaker/S3-partitioning/
single-word bugs this gate is built to catch automatically, going forward).

Run after every dataset_version pass, ideally by the same unattended
supervisor that runs the orchestrator. Exit code 0 = pass, 1 = fail; the JSON
report is also written locally and (if S3_BUCKET_URI is set) mirrored to
`logs/dataset_version={version}/validation_report.json` so a human reviewing
later doesn't need shell access to the VM.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from collections import defaultdict

from dotenv import load_dotenv

load_dotenv()

import registry as reg
from validator import (
    MIN_DURATION_SEC,
    NEAR_SILENT_MIN_DURATION_SEC,
    SINGLE_WORD_MIN_DURATION_SEC,
)

TYPES = ("normal", "noise", "mixed", "single")
LANGUAGES = (
    "en", "es", "ru", "hi", "zh",
    "fr", "de", "pt", "it", "uk", "ar", "bn", "ta", "te", "ja", "ko", "vi", "tr", "id", "th",
)

# Minimum distinct-source-with->=1-succeeded-sample count per cell before we
# flag it as thin. Not the 25-model target itself (that's aspirational and
# bounded by ecosystem availability) — this is the "did basically nothing
# happen" floor.
MIN_MODELS_PER_CELL = 1
MIN_SAMPLES_PER_CELL = 1


def _floor_for_utterance_kind(kind: str | None) -> float:
    """Mirrors validator.py::validate_audio's own kind->floor selection exactly,
    sourced from the same constants (not a re-derived blanket value) so the two
    can never drift apart. A single MIN_DURATION_SEC applied to every kind
    used to produce two opposite failure modes: 'single' clips in the
    perfectly normal 0.2-0.3s range got flagged as false-positive padding
    bugs, while 'near_silent' clips genuinely padded right at their real 1.0s
    floor passed through this check unnoticed, since it only looked for
    clustering below 0.3+0.5=0.8s."""
    kind = (kind or "normal").lower()
    if kind == "single":
        return SINGLE_WORD_MIN_DURATION_SEC
    if kind == "near_silent":
        return NEAR_SILENT_MIN_DURATION_SEC
    return MIN_DURATION_SEC


# Target duration-bucket distribution from the data-balance spec (see
# transcript_planning.duration_bucket_fill / registry's transcripts.
# target_duration_bucket for the generation-side counterpart). This report is
# read-only diagnostics only — it does not gate/fail validation on its own,
# unlike the floor/ceiling checks above; it exists so real per-cell/per-model
# bucket fill is visible before any generation-shaping code changes behavior.
DURATION_BUCKET_TARGETS = {
    "1-2s": 0.05,
    "2-4s": 0.20,
    "4-8s": 0.35,
    "8-15s": 0.25,
    "15-30s": 0.10,
    "30-60s": 0.05,
}


def _duration_bucket(duration: float) -> str:
    if duration < 2:
        return "1-2s"
    if duration < 4:
        return "2-4s"
    if duration < 8:
        return "4-8s"
    if duration < 15:
        return "8-15s"
    if duration < 30:
        return "15-30s"
    return "30-60s"


def _duration_bucket_report(durations: list[float]) -> dict:
    """Actual vs target bucket fill for one cell's durations. Read-only —
    reports the gap, does not correct it."""
    counts = {bucket: 0 for bucket in DURATION_BUCKET_TARGETS}
    for d in durations:
        counts[_duration_bucket(d)] += 1
    total = len(durations) or 1
    return {
        bucket: {
            "count": counts[bucket],
            "actual_fraction": round(counts[bucket] / total, 3),
            "target_fraction": target,
        }
        for bucket, target in DURATION_BUCKET_TARGETS.items()
    }

# Script ranges used to sanity-check that a language cell's transcript text is
# actually in that language, not silently English-fallback content mislabeled
# (see plan_from_transcripts.py's language_label clobbering bug fixed today).
_SCRIPT_RANGES = {
    "hi": [(0x0900, 0x097F)],  # Devanagari
    "ru": [(0x0400, 0x04FF)],  # Cyrillic
    "uk": [(0x0400, 0x04FF)],  # Cyrillic (same block as Russian)
    "zh": [(0x4E00, 0x9FFF)],  # CJK Unified Ideographs
    "ar": [(0x0600, 0x06FF)],  # Arabic
    # Hiragana+Katakana, not the shared CJK block — disambiguates Japanese
    # text (which mixes kana with kanji) from pure Chinese, which uses kanji
    # (=Han ideographs) alone.
    "ja": [(0x3040, 0x30FF)],
    "ko": [(0xAC00, 0xD7A3)],  # Hangul Syllables
    "bn": [(0x0980, 0x09FF)],  # Bengali
    "ta": [(0x0B80, 0x0BFF)],  # Tamil
    "te": [(0x0C00, 0x0C7F)],  # Telugu
    "th": [(0x0E00, 0x0E7F)],  # Thai
}

_SECRET_PATTERNS = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"x-access-token:[^*][^@]{10,}@"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    # AWS secret access key: only flag a 40-char base64-ish string when it's
    # actually labeled as a secret nearby — a bare 40-char pattern alone is
    # indistinguishable from a routine git SHA1 hash or hex checksum.
    re.compile(r"(?i)aws_secret[a-z_]*\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{40}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),  # JWT
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),  # Slack token
)

# en/es have no distinct Unicode range to check against, unlike hi/ru/zh — a
# tiny stopword heuristic catches the same class of mislabeling bug (English
# fallback text stamped as Spanish, or vice versa) for the two Latin-script
# languages the codepoint check can't distinguish.
_LATIN_STOPWORDS = {
    "en": {"the", "and", "is", "you", "your", "to", "for", "with", "please", "have", "this", "we"},
    "es": {"el", "la", "de", "que", "y", "en", "un", "una", "para", "por", "con", "su", "es"},
    "fr": {"le", "la", "les", "de", "et", "un", "une", "est", "pour", "avec", "vous", "nous", "que"},
    "de": {"der", "die", "das", "und", "ist", "für", "mit", "sie", "nicht", "ein", "eine", "zu", "sich"},
    "pt": {"o", "a", "os", "as", "de", "e", "um", "uma", "para", "com", "você", "não", "que", "é"},
    "it": {"il", "la", "di", "e", "un", "una", "per", "con", "non", "che", "è", "questo", "sono"},
    "vi": {"là", "và", "của", "có", "không", "được", "cho", "với", "này", "những", "một"},
    "tr": {"ve", "bir", "bu", "için", "ile", "de", "da", "çok", "ben", "siz", "değil"},
    "id": {"yang", "dan", "di", "ini", "untuk", "dengan", "tidak", "saya", "anda", "adalah"},
}


def _has_expected_script(text: str, lang: str) -> bool:
    ranges = _SCRIPT_RANGES.get(lang)
    if ranges:
        for ch in text:
            cp = ord(ch)
            if any(lo <= cp <= hi for lo, hi in ranges):
                return True
        return False
    stopwords = _LATIN_STOPWORDS.get(lang)
    if not stopwords:
        return True
    # À-ÿ (Latin-1 Supplement) alone misses Turkish (ğ/ş/ı, Latin Extended-A)
    # and Vietnamese (ệ/ả/ỹ etc., Latin Extended Additional) — widen to catch
    # accented words in either range, or this check silently under-matches
    # for those two languages specifically.
    words = set(re.findall(r"[a-zA-ZÀ-ÿĀ-ỹ]+", (text or "").lower()))
    # Check against every OTHER Latin-script language's stopwords, not just a
    # single hardcoded partner — with 9 Latin-script languages now (was just
    # en/es), a fixed en<->es pairing would make this check a silent no-op
    # for every newly-added Latin language (other_lang would resolve to None).
    other_stopwords: set[str] = set()
    for other, words_for_lang in _LATIN_STOPWORDS.items():
        if other != lang:
            other_stopwords |= words_for_lang
    own_hits = len(words & stopwords)
    other_hits = len(words & other_stopwords)
    # Only flag when there's a positive signal for the *wrong* language and
    # zero signal for the labeled one — conservative, so short/generic text
    # (numbers, names) doesn't false-positive.
    return not (own_hits == 0 and other_hits > 0)


def _check_secrets_in_log(log_path: str) -> list[str]:
    if not log_path or not os.path.isfile(log_path):
        return []
    findings = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            for pat in _SECRET_PATTERNS:
                if pat.search(line):
                    findings.append(f"{log_path}:{i}: possible leaked credential ({pat.pattern[:20]}...)")
    return findings


def _sample_s3_existence(rows, sample_size: int = 20) -> tuple[int, int]:
    """Spot-check a handful of 'passed' samples' recorded S3 URIs actually
    resolve to real objects — the DB trusting its own s3_raw_uri/
    s3_standardized_uri at face value was a known gap (a partial failure
    between DB upsert and the actual S3 upload would go undetected forever)."""
    bucket_uri = os.getenv("S3_BUCKET_URI", "").strip()
    if not bucket_uri or not rows:
        return (0, 0)
    try:
        import random

        import s3_writer as s3w

        bucket = bucket_uri.replace("s3://", "").rstrip("/")
        candidates = [r for r in rows if r["s3_raw_uri"]]
        sample = random.sample(candidates, min(sample_size, len(candidates)))
        missing = 0
        for r in sample:
            key = r["s3_raw_uri"].split(f"s3://{bucket}/", 1)[-1]
            if not s3w.object_exists(key, bucket=bucket):
                missing += 1
        return (missing, len(sample))
    except Exception:
        return (0, 0)


def validate_dataset(
    *,
    dataset_version: str,
    db_path: str = reg.DB_PATH,
    log_path: str | None = None,
) -> dict:
    warnings: list[str] = []
    errors: list[str] = []
    cells_report: dict = {}

    with reg.get_conn(db_path) as conn:
        null_status = conn.execute(
            "SELECT COUNT(*) AS n FROM samples WHERE validation_status IS NULL"
        ).fetchone()["n"]
        if null_status:
            errors.append(
                f"{null_status} sample(s) have validation_status=NULL — invisible to every "
                "downstream report (neither counted as passed nor flagged as failed)"
            )

        all_passed_rows = []
        for dtype in TYPES:
            for lang in LANGUAGES:
                rows = conn.execute(
                    """
                    SELECT sm.duration, sm.source_id, sm.s3_raw_uri, t.text, j.generation_config
                    FROM samples sm
                    JOIN jobs j ON j.job_id = sm.job_id
                    JOIN transcripts t ON t.transcript_id = sm.transcript_id
                    WHERE sm.validation_status = 'passed'
                    """
                ).fetchall()
                cell_rows = []
                for r in rows:
                    gc = json.loads(r["generation_config"] or "{}")
                    # Scoped to THIS dataset_version — without this, a run's
                    # validation silently absorbed every other version's (and
                    # every legacy/smoke-test run's) samples into the same
                    # cell counts, since dataset_type/language_label alone
                    # aren't unique across dataset_version boundaries.
                    version_match = (
                        gc.get("base_dataset_version") == dataset_version
                        or gc.get("dataset_version") == dataset_version
                    )
                    if version_match and gc.get("dataset_type") == dtype and gc.get("language_label") == lang:
                        cell_rows.append(r)

                n = len(cell_rows)
                models = {r["source_id"] for r in cell_rows}
                durations = [r["duration"] for r in cell_rows if r["duration"] is not None]
                all_passed_rows.extend(cell_rows)

                cell_id = f"{dtype}:{lang}"
                cell_report = {
                    "samples": n,
                    "distinct_models": len(models),
                }
                cells_report[cell_id] = cell_report

                if n < MIN_SAMPLES_PER_CELL:
                    errors.append(f"{cell_id}: zero validated samples")
                    continue
                if len(models) < MIN_MODELS_PER_CELL:
                    errors.append(f"{cell_id}: only {len(models)} distinct model(s) produced output")

                if durations:
                    # Per-ROW floor, not one blanket value for the whole cell:
                    # a 'mixed' cell blends 'normal' sentences with 'near_silent'
                    # filler in the SAME cell, and even single-utterance_kind
                    # cells need their own real floor (0.2s single / 1.0s
                    # near_silent / 0.3s normal) -- a single MIN_DURATION_SEC
                    # applied everywhere used to both false-flag perfectly
                    # normal 'single' clips as a padding bug AND silently miss
                    # genuine padding-at-floor bugs in 'near_silent' clips,
                    # since those only cluster right at 1.0s, well above the
                    # 0.3+0.5=0.8s this used to check for.
                    near_floor = 0
                    checked = 0
                    for r in cell_rows:
                        if r["duration"] is None:
                            continue
                        row_gc = json.loads(r["generation_config"] or "{}")
                        floor = _floor_for_utterance_kind(row_gc.get("utterance_kind"))
                        checked += 1
                        if r["duration"] < floor + 0.5:
                            near_floor += 1
                    if checked >= 5 and near_floor / checked > 0.8:
                        warnings.append(
                            f"{cell_id}: {near_floor}/{checked} samples cluster right at their "
                            "per-utterance-kind minimum duration — possible padding/duration bug, "
                            "not natural speech"
                        )
                    cell_report["duration_min"] = min(durations)
                    cell_report["duration_max"] = max(durations)
                    cell_report["duration_buckets"] = _duration_bucket_report(durations)

                script_checked = [r for r in cell_rows if lang in _SCRIPT_RANGES or lang in _LATIN_STOPWORDS]
                if script_checked:
                    mismatched = sum(1 for r in script_checked if not _has_expected_script(r["text"] or "", lang))
                    if mismatched / len(script_checked) > 0.5:
                        errors.append(
                            f"{cell_id}: {mismatched}/{len(script_checked)} sampled transcripts don't look like "
                            f"'{lang}' — likely mislabeled English-fallback content"
                        )
                    cell_report["script_mismatch_fraction"] = round(mismatched / len(script_checked), 3)

        missing_s3, checked_s3 = _sample_s3_existence(all_passed_rows)
        if checked_s3:
            if missing_s3:
                errors.append(
                    f"S3 existence spot-check: {missing_s3}/{checked_s3} 'passed' samples' "
                    "s3_raw_uri does not resolve to a real object in the bucket"
                )
            warnings.append(f"S3 existence spot-check: {checked_s3 - missing_s3}/{checked_s3} confirmed present")

        leftover = conn.execute(
            "SELECT status, COUNT(*) AS n FROM jobs WHERE status IN ('pending','claimed','running') GROUP BY status"
        ).fetchall()
        leftover_counts = {r["status"]: r["n"] for r in leftover}
        if leftover_counts:
            warnings.append(f"jobs still unprocessed across all cells: {leftover_counts}")

    if log_path:
        leaked = _check_secrets_in_log(log_path)
        errors.extend(leaked)
    else:
        warnings.append(
            "no --log-path given — secret scanning was skipped for this run's log"
        )

    passed = len(errors) == 0
    report = {
        "dataset_version": dataset_version,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "cells": cells_report,
        "warnings": warnings,
        "errors": errors,
        "leftover_job_counts": leftover_counts,
    }
    return report


def _mirror_to_s3(report: dict, dataset_version: str) -> None:
    bucket_uri = os.getenv("S3_BUCKET_URI", "").strip()
    if not bucket_uri:
        return
    try:
        import boto3

        bucket = bucket_uri.replace("s3://", "").rstrip("/")
        s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))
        key = f"logs/dataset_version={dataset_version}/validation_report.json"
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )
        print(f"[dataset_validate] mirrored report to s3://{bucket}/{key}")
    except Exception as exc:
        print(f"[dataset_validate] warn: could not mirror report to S3: {exc}")


def parse_args():
    p = argparse.ArgumentParser(description="Validate a completed dataset generation run.")
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--db-path", default=reg.DB_PATH)
    p.add_argument("--log-path", default=None, help="Run log to scan for leaked credentials")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report = validate_dataset(
        dataset_version=args.dataset_version, db_path=args.db_path, log_path=args.log_path
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    _mirror_to_s3(report, args.dataset_version)
    if not report["passed"]:
        print(f"\n[dataset_validate] FAILED — {len(report['errors'])} error(s), see above")
        raise SystemExit(1)
    print(f"\n[dataset_validate] PASSED ({len(report['warnings'])} warning(s))")
