"""Export registry transcripts to CSV (brief compliance).

Usage:
  python export_transcripts.py --out transcripts.csv
  python -m pipeline export-csv --out transcripts.csv

Global variables:
    CSV_FIELDS: Column order for the export, and the set of transcript fields
        that leave the database. Fixed rather than derived from whatever the
        rows happen to contain, so the file is stable across runs.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

import registry as reg

CSV_FIELDS = [
    "transcript_id",
    "text",
    "language",
    "language_code",
    "script",
    "domain",
    "scenario",
    "emotion",
    "speaking_style",
    "word_count",
    "char_count",
    "gen_model",
    "prompt_version",
    "utterance_kind",
    "speech_variant",
    "created_at",
]


def list_transcripts(
    *,
    prompt_version: Optional[str] = None,
    gen_model: Optional[str] = None,
    limit: Optional[int] = None,
    transcript_ids: Optional[list] = None,
    db_path: str = reg.DB_PATH,
) -> list:
    clauses = []
    params: list = []
    if prompt_version:
        clauses.append("prompt_version=?")
        params.append(prompt_version)
    if gen_model:
        clauses.append("gen_model=?")
        params.append(gen_model)
    if transcript_ids:
        placeholders = ",".join("?" * len(transcript_ids))
        clauses.append(f"transcript_id IN ({placeholders})")
        params.extend(transcript_ids)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM transcripts {where} ORDER BY created_at, transcript_id"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)
    with reg.get_conn(db_path) as conn:
        return conn.execute(sql, params).fetchall()


def export_transcripts_csv(
    out_path: str,
    *,
    prompt_version: Optional[str] = None,
    gen_model: Optional[str] = None,
    limit: Optional[int] = None,
    transcript_ids: Optional[list] = None,
    db_path: str = reg.DB_PATH,
) -> int:
    """`transcript_ids` is C's audit-only hook — export exactly the transcript
    set a provider-group in a mixed cell was planned against (see
    jarvis_orchestrator.py's provider grouping), for a human to eyeball that
    each provider's models really did get the same sentences. Not read back by
    any planning code — this codebase has no other place where a CSV is a
    source of truth for planning, and this deliberately doesn't start being
    the first one.
    """
    reg.init_db(db_path)
    rows = list_transcripts(
        prompt_version=prompt_version,
        gen_model=gen_model,
        limit=limit,
        transcript_ids=transcript_ids,
        db_path=db_path,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    # utf-8-sig (not plain utf-8): prepends a BOM so Excel and other CSV
    # viewers auto-detect UTF-8 instead of falling back to the system ANSI
    # codepage, which mojibakes non-English transcript text while leaving
    # English rows looking fine — same fix as s3_writer.put_text's `bom=`.
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in CSV_FIELDS})
    print(f"wrote {len(rows)} transcripts -> {out_path}")
    return len(rows)


def parse_args():
    p = argparse.ArgumentParser(description="Export transcripts table to CSV.")
    p.add_argument("--out", default="transcripts.csv", help="Output CSV path")
    p.add_argument("--prompt-version", default=None)
    p.add_argument("--gen-model", default=None)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_transcripts_csv(
        args.out,
        prompt_version=args.prompt_version,
        gen_model=args.gen_model,
        limit=args.limit,
    )
