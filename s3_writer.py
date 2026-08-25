"""Deterministic per-object S3 writes (brief §7) — replaces run_script.py's folder-level
`aws s3 sync`. Every key is a pure function of (provider, model, language, sample_id, ...),
so retrying a job re-derives the same key instead of appending a duplicate; `object_exists`
lets a worker skip re-uploading work that already landed.

Global variables:
    AWS_REGION: Region for the boto3 client (default ap-south-1).
    S3_BUCKET_URI: Destination bucket as `s3://name`. Required for any upload.
    DATASET_VERSION: Written into every key as `dataset_version=`, so
        regenerating a dataset doesn't overwrite the previous one.
    _client: Lazily built boto3 client, reused for the process. Built on first
        use rather than at import so that modules importing this file don't
        need credentials just to read a key-building helper.

This module defines no classes.
"""
import hashlib
import json
import os
import re
import socket
from typing import Optional

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET_URI = os.getenv("S3_BUCKET_URI", "")
DATASET_VERSION = os.getenv("DATASET_VERSION", "v1")

_client = None
_machine_tag: Optional[str] = None


def machine_tag() -> str:
    """A short, stable per-machine identifier, embedded in every sample_id this
    process writes so two independent VMs can never collide on the same S3 key.

    make_job_id (registry.py) is a pure content hash of (source_id, transcript_id,
    voice_id, config) with no machine identity — by design, so retrying the SAME
    job on the SAME machine re-derives the same key instead of duplicating work.
    But reconcile_cross_machine.py exists specifically to align two independently-
    run machines onto overlapping transcript/source assignments, and both machines
    share one S3 bucket with plain put_object writes (no conditional/If-None-Match
    check) — so if both ever compute the identical job_id for the identical
    (source, transcript, voice, config) tuple, whichever uploads second silently
    overwrites the first machine's audio, with both local databases still
    believing their own sample succeeded. Falls back through MACHINE_ID ->
    CHECKPOINT_TAG (already set per-VM for checkpoint namespacing) -> hostname,
    so this works even on a machine where nobody remembered to set either env var.
    """
    global _machine_tag
    if _machine_tag is not None:
        return _machine_tag
    raw = os.getenv("MACHINE_ID") or os.getenv("CHECKPOINT_TAG") or socket.gethostname() or "unknown"
    _machine_tag = re.sub(r"[^A-Za-z0-9_-]", "-", raw.strip())[:32] or "unknown"
    return _machine_tag


def get_s3_client():
    global _client
    if _client is None:
        _client = boto3.client("s3", region_name=AWS_REGION)
    return _client


def bucket_name(s3_uri: str = None) -> str:
    s3_uri = s3_uri or S3_BUCKET_URI
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"S3_BUCKET_URI must look like s3://bucket-name, got: {s3_uri!r}")
    return s3_uri[len("s3://"):].rstrip("/")


def current_dataset_version(dataset_version: Optional[str] = None) -> str:
    return (dataset_version or os.getenv("DATASET_VERSION") or DATASET_VERSION).strip() or "v1"


def hierarchical_raw_root(
    base_version: str,
    dataset_type: str,
    language: str,
) -> str:
    base = (base_version or "").strip().rstrip("/")
    dtype = (dataset_type or "normal").strip().lower()
    lang = (language or "unknown").strip().lower()
    return f"raw/{base}/models/types/{dtype}/{lang}"


def _use_hierarchical_layout(generation_config: Optional[dict] = None) -> bool:
    if os.getenv("S3_LAYOUT", "").strip().lower() == "hierarchical":
        return True
    if generation_config:
        return bool(
            generation_config.get("base_dataset_version")
            and generation_config.get("dataset_type")
        )
    return False


def _layout_parts(generation_config: Optional[dict]) -> tuple[str, str, str]:
    gen = generation_config or {}
    base = str(gen.get("base_dataset_version") or gen.get("dataset_version") or current_dataset_version())
    dtype = str(gen.get("dataset_type") or "normal")
    lang = str(gen.get("language_label") or "unknown")
    return base, dtype, lang


# --------------------------------------------------------------------- deterministic keys

def raw_prefix(
    provider: str,
    model: str,
    language: str,
    sample_id: str,
    dataset_version: Optional[str] = None,
    generation_config: Optional[dict] = None,
) -> str:
    if _use_hierarchical_layout(generation_config):
        base, dtype, lang = _layout_parts(generation_config)
        root = hierarchical_raw_root(base, dtype, lang)
        return f"{root}/provider={provider}/model={model}/sample_id={sample_id}"
    dataset_version = current_dataset_version(dataset_version)
    return (f"raw/dataset_version={dataset_version}/provider={provider}/model={model}/"
            f"language={language}/sample_id={sample_id}")


def language_prefix(
    provider: str,
    model: str,
    language: str,
    dataset_version: Optional[str] = None,
    generation_config: Optional[dict] = None,
) -> str:
    """Prefix that holds sample_id=* folders — also where master_meta_data.csv lives."""
    if _use_hierarchical_layout(generation_config):
        base, dtype, lang = _layout_parts(generation_config)
        return f"{hierarchical_raw_root(base, dtype, lang)}/provider={provider}/model={model}"
    dataset_version = current_dataset_version(dataset_version)
    return (f"raw/dataset_version={dataset_version}/provider={provider}/model={model}/"
            f"language={language}")


def model_partition(
    adapter_key: str,
    voice_id: Optional[str] = None,
    hf_model_id: Optional[str] = None,
) -> str:
    """S3 model= folder name. Prefer the concrete voice/model id when present so
    Deepgram Aura voices become sibling prefixes under provider=Deepgram/.

    The generic `hf_tts` adapter fronts many distinct Hugging Face repos, so it
    always partitions by the real repo name (e.g. `mms-tts-eng` from
    `facebook/mms-tts-eng`) regardless of S3_MODEL_PARTITION_MODE — otherwise
    every Hub model collapses into a single indistinguishable model=hf_tts/
    folder.
    """
    def _safe(value: str) -> str:
        return str(value).strip().replace("/", "-").replace(" ", "_")

    if adapter_key == "hf_tts" and hf_model_id and str(hf_model_id).strip():
        repo_name = str(hf_model_id).strip().split("/")[-1]
        return _safe(repo_name)

    mode = (os.getenv("S3_MODEL_PARTITION_MODE") or "").strip().lower()
    if mode == "adapter_only":
        return _safe(adapter_key)
    if voice_id and str(voice_id).strip() and str(voice_id).strip().lower() not in ("none", "null"):
        # Keep S3 key-safe: voices are already slug-like (aura-2-asteria-en).
        return _safe(voice_id)
    return _safe(adapter_key)


def standardized_prefix(
    sample_rate: int,
    language: str,
    model: str,
    dataset_version: Optional[str] = None,
    generation_config: Optional[dict] = None,
) -> str:
    if _use_hierarchical_layout(generation_config):
        base, dtype, lang = _layout_parts(generation_config)
        return (
            f"standardized/{base}/models/types/{dtype}/{lang}/"
            f"sample_rate={sample_rate}/model={model}"
        )
    dataset_version = current_dataset_version(dataset_version)
    return (f"standardized/dataset_version={dataset_version}/sample_rate={sample_rate}/"
            f"language={language}/model={model}")


def quarantine_key(category: str, sample_id: str, filename: str) -> str:
    assert category in ("validation_failed", "corrupted", "license_review")
    return f"quarantine/{category}/{sample_id}/{filename}"


def manifest_key(filename: str, dataset_version: Optional[str] = None) -> str:
    dataset_version = current_dataset_version(dataset_version)
    return f"manifests/dataset_version={dataset_version}/{filename}"


def checkpoint_key(filename: str = "jarvis_checkpoint.json", dataset_version: Optional[str] = None) -> str:
    dataset_version = current_dataset_version(dataset_version)
    return f"logs/dataset_version={dataset_version}/{filename}"


def log_key(pipeline_run_id: str, filename: str) -> str:
    return f"logs/pipeline_run={pipeline_run_id}/{filename}"


# --------------------------------------------------------------------------------- writes

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def object_exists(key: str, bucket: Optional[str] = None) -> bool:
    bucket = bucket or bucket_name()
    client = get_s3_client()
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def get_text(key: str, bucket: Optional[str] = None) -> str:
    bucket = bucket or bucket_name()
    body = get_s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
    return body.decode("utf-8")


def get_json(key: str, bucket: Optional[str] = None) -> dict:
    return json.loads(get_text(key, bucket=bucket))


def put_file(key: str, local_path: str, bucket: Optional[str] = None) -> dict:
    bucket = bucket or bucket_name()
    checksum = _sha256_file(local_path)
    client = get_s3_client()
    with open(local_path, "rb") as f:
        client.put_object(
            Bucket=bucket, Key=key, Body=f,
            ServerSideEncryption="AES256",
            Metadata={"sha256": checksum},
        )
    return {
        "s3_uri": f"s3://{bucket}/{key}",
        "checksum_sha256": checksum,
        "size_bytes": os.path.getsize(local_path),
    }


def put_text(key: str, text: str, content_type: str = "text/plain",
             bucket: Optional[str] = None, *, if_match: Optional[str] = None,
             if_none_match: Optional[str] = None, bom: bool = False) -> dict:
    """if_match/if_none_match enable optimistic-concurrency writes: pass the
    ETag last read for this key (if_match) or "*" (if_none_match, meaning "only
    if the key doesn't exist yet") to make boto3 raise a PreconditionFailed
    ClientError instead of silently overwriting a write that landed in
    between this caller's read and this put — used by
    master_metadata.upsert_row_from_sidecar's read-merge-write cycle across
    two machines sharing one S3 bucket.

    `bom` prepends a UTF-8 byte-order-mark — opt in for CSV output only.
    Excel (and several other CSV viewers) auto-detect UTF-8 correctly ONLY
    when a BOM is present; without one they fall back to the system's ANSI
    codepage, which silently mojibakes anything non-ASCII (Cyrillic, Arabic,
    CJK, etc.) while leaving pure-English rows looking fine — exactly the
    "only non-English languages are garbled" symptom this fixes. The
    underlying bytes were always correct UTF-8; nothing here was ever losing
    data, Excel was just guessing the wrong encoding. Never set this for
    JSON/JSONL — a leading BOM there can break stricter parsers."""
    bucket = bucket or bucket_name()
    bom_prefix = "\N{ZERO WIDTH NO-BREAK SPACE}" if bom else ""
    body = (bom_prefix + text).encode("utf-8")
    checksum = hashlib.sha256(body).hexdigest()
    client = get_s3_client()
    extra: dict = {}
    if if_match is not None:
        extra["IfMatch"] = if_match
    if if_none_match is not None:
        extra["IfNoneMatch"] = if_none_match
    client.put_object(
        Bucket=bucket, Key=key, Body=body, ContentType=content_type,
        ServerSideEncryption="AES256", Metadata={"sha256": checksum},
        **extra,
    )
    return {"s3_uri": f"s3://{bucket}/{key}", "checksum_sha256": checksum}


def put_json(key: str, obj: dict, bucket: Optional[str] = None) -> dict:
    bucket = bucket or bucket_name()
    body = json.dumps(obj, indent=2, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
    checksum = hashlib.sha256(body).hexdigest()
    client = get_s3_client()
    client.put_object(
        Bucket=bucket, Key=key, Body=body, ContentType="application/json",
        ServerSideEncryption="AES256", Metadata={"sha256": checksum},
    )
    return {"s3_uri": f"s3://{bucket}/{key}", "checksum_sha256": checksum}
