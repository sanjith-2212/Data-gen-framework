"""Aggregate master_meta_data.csv under each raw language= prefix.

Written automatically after each successful sample upload, and rebuilt at the
end of `python -m pipeline run …` / `python -m pipeline master-meta`.

Global variables:
    MASTER_NAME: Filename written at each `language=` prefix.
    CSV_FIELDS: Column order for that file, and the authoritative list of what
        a row contains. Fixed and explicit so the CSV stays diffable and every
        row has the same columns even when a provider supplies only some of
        them — one sample's metadata.json is missing keys another one has.

This module defines no classes.
"""
from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from botocore.exceptions import ClientError

import s3_writer as s3w

MASTER_NAME = "master_meta_data.csv"
COMBINED_MASTER_NAME = "master_meta_data_all_languages.csv"

CSV_FIELDS = [
    "sample_id",
    "job_id",
    "source_id",
    "voice_id",
    "transcript_id",
    "transcript_text",
    "data_class",
    "hf_dataset",
    "hf_config",
    "hf_split",
    "validation_passed",
    "duration_sec",
    "sample_rate",
    "channels",
    "rms",
    "peak_amplitude",
    "clipping_pct",
    "silence_pct",
    "failure_reasons",
    "raw_checksum_sha256",
    "s3_metadata_uri",
    "s3_wav_uri",
    "s3_sample_prefix",
    "dataset_variant",
    "transcript_share_mode",
    "share_ratio",
    "hybrid_ratio",
    "language_label",
    "utterance_kind",
    "speech_variant",
]


def language_prefix_from_meta_key(meta_key: str) -> str:
    """…/language=xx/sample_id=SMP/metadata.json → …/language=xx"""
    if "/sample_id=" not in meta_key:
        raise ValueError(f"not a sample metadata key: {meta_key}")
    return meta_key.rsplit("/sample_id=", 1)[0]


def master_key(lang_prefix: str) -> str:
    return f"{lang_prefix.rstrip('/')}/{MASTER_NAME}"


def combined_master_key(dataset_version: str = s3w.DATASET_VERSION) -> str:
    return f"raw/dataset_version={dataset_version}/{COMBINED_MASTER_NAME}"


def row_from_sidecar(meta: dict, meta_key: str, bucket: str) -> dict:
    validation = meta.get("validation") or {}
    gen = meta.get("generation_config") or {}
    sample_prefix = meta_key[: -len("/metadata.json")]
    wav_key = f"{sample_prefix}/original.wav"
    return {
        "sample_id": meta.get("sample_id") or "",
        "job_id": meta.get("job_id", ""),
        "source_id": meta.get("source_id", ""),
        "voice_id": meta.get("voice_id") or "",
        "transcript_id": meta.get("transcript_id", ""),
        "transcript_text": meta.get("transcript_text") or "",
        "data_class": meta.get("data_class", ""),
        "hf_dataset": gen.get("hf_dataset") or meta.get("hf_dataset") or "",
        "hf_config": gen.get("hf_config") or "",
        "hf_split": gen.get("hf_split") or "",
        "validation_passed": validation.get("passed", ""),
        "duration_sec": validation.get("duration_sec", ""),
        "sample_rate": validation.get("sample_rate", ""),
        "channels": validation.get("channels", ""),
        "rms": validation.get("rms", ""),
        "peak_amplitude": validation.get("peak_amplitude", ""),
        "clipping_pct": validation.get("clipping_pct", ""),
        "silence_pct": validation.get("silence_pct", ""),
        "failure_reasons": "; ".join(validation.get("failure_reasons") or []),
        "raw_checksum_sha256": meta.get("raw_checksum_sha256", ""),
        "s3_metadata_uri": f"s3://{bucket}/{meta_key}",
        "s3_wav_uri": f"s3://{bucket}/{wav_key}",
        "s3_sample_prefix": f"s3://{bucket}/{sample_prefix}",
        "dataset_variant": gen.get("dataset_variant", ""),
        "transcript_share_mode": gen.get("transcript_share_mode", ""),
        "share_ratio": gen.get("share_ratio", ""),
        "hybrid_ratio": gen.get("hybrid_ratio", ""),
        "language_label": gen.get("language_label", ""),
        "utterance_kind": gen.get("utterance_kind", ""),
        "speech_variant": gen.get("speech_variant", ""),
    }


def rows_to_csv(rows: List[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in sorted(
        rows,
        key=lambda r: (str(r.get("voice_id") or ""), str(r.get("sample_id") or "")),
    ):
        writer.writerow(row)
    return buf.getvalue()


def iter_metadata_keys(prefix: str, bucket: str) -> Iterable[str]:
    client = s3w.get_s3_client()
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix.rstrip("/") + "/"}
        if token:
            kwargs["ContinuationToken"] = token
        resp = client.list_objects_v2(**kwargs)
        for obj in resp.get("Contents") or []:
            key = obj["Key"]
            if key.endswith("/metadata.json") and "/sample_id=" in key:
                yield key
        if not resp.get("IsTruncated"):
            break
        token = resp.get("NextContinuationToken")


def load_json(bucket: str, key: str) -> dict:
    body = s3w.get_s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
    return json.loads(body.decode("utf-8"))


def upload_master_csv(
    lang_prefix: str,
    rows: List[dict],
    bucket: Optional[str] = None,
    *,
    quiet: bool = False,
) -> str:
    bucket = bucket or s3w.bucket_name()
    key = master_key(lang_prefix)
    body = rows_to_csv(rows)
    result = s3w.put_text(key, body, content_type="text/csv", bucket=bucket, bom=True)
    if not quiet:
        print(f"  master_meta_data.csv → {result['s3_uri']} ({len(rows)} rows)")
    return result["s3_uri"]


def upsert_row_from_sidecar(
    meta: dict,
    meta_key: str,
    bucket: Optional[str] = None,
    *,
    quiet: bool = True,
    max_attempts: int = 5,
) -> str:
    """Merge one sample into the language-prefix master CSV (create if missing).

    Uses S3 conditional writes (ETag-based optimistic concurrency) to close a
    real lost-update race: two machines' workers can each land a different
    sample under the same language= prefix around the same time, both read
    the current CSV, both merge in their own new row, and — with a plain
    unconditional put_object like this used to be — whichever one uploads
    last silently overwrites the other's row entirely, even though both
    samples' own metadata.json sidecars (separate S3 keys) landed safely. On
    a conflict (someone else wrote in between this read and this write) the
    whole read-merge-write cycle retries with the now-current CSV, rather
    than giving up and losing the row. Falls back to the old unconditional
    behavior if this S3-compatible endpoint doesn't support conditional
    writes at all, so the feature doesn't just start hard-failing there.
    """
    bucket = bucket or s3w.bucket_name()
    lang_prefix = language_prefix_from_meta_key(meta_key)
    new_row = row_from_sidecar(meta, meta_key, bucket)
    sample_id = str(new_row.get("sample_id") or "")
    key = master_key(lang_prefix)
    conditional_supported = True
    rows: List[dict] = []

    for _attempt in range(max_attempts):
        existing: Dict[str, dict] = {}
        etag: Optional[str] = None
        try:
            obj = s3w.get_s3_client().get_object(Bucket=bucket, Key=key)
            etag = obj["ETag"]
            raw = obj["Body"].read()
            # utf-8-sig strips a leading BOM if present (see put_text's `bom=`
            # param) and is a no-op otherwise, so this reads both old
            # BOM-less files and new BOM-prefixed ones correctly — plain
            # "utf-8" would leave the BOM glued onto the first header name
            # ("﻿sample_id") and silently break that column forever.
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            for row in reader:
                sid = str(row.get("sample_id") or "")
                if sid:
                    existing[sid] = row
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in ("NoSuchKey", "404"):
                raise
        except Exception:
            pass

        if sample_id:
            existing[sample_id] = new_row
        rows = list(existing.values())
        body = rows_to_csv(rows)

        try:
            if conditional_supported:
                if etag is not None:
                    result = s3w.put_text(key, body, content_type="text/csv", bucket=bucket, if_match=etag, bom=True)
                else:
                    result = s3w.put_text(key, body, content_type="text/csv", bucket=bucket, if_none_match="*", bom=True)
            else:
                result = s3w.put_text(key, body, content_type="text/csv", bucket=bucket, bom=True)
            if not quiet:
                print(f"  master_meta_data.csv → {result['s3_uri']} ({len(rows)} rows)")
            return result["s3_uri"]
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in ("PreconditionFailed", "412"):
                continue  # someone else wrote in between -- retry the whole cycle
            if code in ("NotImplemented", "InvalidRequest") and conditional_supported:
                conditional_supported = False
                continue
            raise

    # Exhausted retries under heavy contention -- last resort: unconditional
    # write so this sample's row isn't dropped outright, accepting the small
    # remaining lost-update risk rather than losing the row entirely.
    result = s3w.put_text(key, rows_to_csv(rows), content_type="text/csv", bucket=bucket, bom=True)
    if not quiet:
        print(
            f"  master_meta_data.csv → {result['s3_uri']} ({len(rows)} rows) "
            f"[unconditional fallback after {max_attempts} conflicts]"
        )
    return result["s3_uri"]


def rebuild_prefix(
    lang_prefix: str,
    bucket: Optional[str] = None,
    *,
    quiet: bool = False,
) -> str:
    bucket = bucket or s3w.bucket_name()
    rows: List[dict] = []
    for meta_key in iter_metadata_keys(lang_prefix, bucket):
        meta = load_json(bucket, meta_key)
        rows.append(row_from_sidecar(meta, meta_key, bucket))
    return upload_master_csv(lang_prefix, rows, bucket=bucket, quiet=quiet)


def rebuild_provider(
    provider: str,
    dataset_version: str = s3w.DATASET_VERSION,
    bucket: Optional[str] = None,
) -> List[str]:
    """Scan all samples under a provider and write master CSV per language= folder."""
    bucket = bucket or s3w.bucket_name()
    root = f"raw/dataset_version={dataset_version}/provider={provider}/"
    grouped: Dict[str, List[dict]] = defaultdict(list)
    n_meta = 0
    for meta_key in iter_metadata_keys(root, bucket):
        n_meta += 1
        meta = load_json(bucket, meta_key)
        lang_prefix = language_prefix_from_meta_key(meta_key)
        grouped[lang_prefix].append(row_from_sidecar(meta, meta_key, bucket))

    print(f"master-meta provider={provider!r}: {n_meta} samples across {len(grouped)} language prefix(es)")
    uris = []
    for lang_prefix, rows in sorted(grouped.items()):
        uris.append(upload_master_csv(lang_prefix, rows, bucket=bucket))
    if not grouped:
        print(f"  (no samples found under s3://{bucket}/{root})")
    return uris


def rebuild_for_source_ids(
    source_ids: Sequence[str],
    db_path: Optional[str] = None,
) -> List[str]:
    """Rebuild master CSVs for every provider used by the given registry sources."""
    import registry as reg

    db_path = db_path or reg.DB_PATH
    providers = set()
    for sid in source_ids:
        src = reg.get_source(sid, db_path=db_path)
        if not src:
            print(f"  [warn] unknown source_id={sid}")
            continue
        providers.add(src["provider"] or src["adapter_key"])

    uris: List[str] = []
    for provider in sorted(providers):
        uris.extend(rebuild_provider(provider))
    return uris


def rebuild_combined_master_csv(
    dataset_version: str = s3w.DATASET_VERSION,
    bucket: Optional[str] = None,
    *,
    quiet: bool = False,
) -> str:
    """Write one combined master CSV for every metadata row in a dataset version."""
    bucket = bucket or s3w.bucket_name()
    root = f"raw/dataset_version={dataset_version}/"
    rows: List[dict] = []
    seen_sample_ids: set[str] = set()
    for meta_key in iter_metadata_keys(root, bucket):
        meta = load_json(bucket, meta_key)
        row = row_from_sidecar(meta, meta_key, bucket)
        sid = str(row.get("sample_id") or "")
        if sid and sid not in seen_sample_ids:
            seen_sample_ids.add(sid)
            rows.append(row)
    key = combined_master_key(dataset_version)
    body = rows_to_csv(rows)
    result = s3w.put_text(key, body, content_type="text/csv", bucket=bucket, bom=True)
    if not quiet:
        print(f"  combined master CSV -> {result['s3_uri']} ({len(rows)} rows)")
    return result["s3_uri"]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Rebuild master metadata CSVs from S3 sidecars.")
    p.add_argument("--provider", default=None)
    p.add_argument("--combined", action="store_true", help="Also write one combined CSV for the dataset version")
    p.add_argument("--dataset-version", default=s3w.DATASET_VERSION)
    args = p.parse_args()

    if args.provider:
        rebuild_provider(args.provider, dataset_version=args.dataset_version)
    if args.combined:
        rebuild_combined_master_csv(dataset_version=args.dataset_version)
