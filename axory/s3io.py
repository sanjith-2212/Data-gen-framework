"""S3 access, with the project's write scope enforced in code.

The operator's constraint is absolute: `s3://detectifai-data/fake` is the only
location this project may write to, and "under no circumstances allowed access
anything else except that bucket, unless explicitly stated". One location is
explicitly stated as readable — the MLAAD reference bucket, which supplies the
voice-cloning reference speakers and the metadata format we copy.

Rather than trusting every call site to remember that, the rule lives here.
`put`/`delete` raise `ScopeViolation` for any target outside the writable
prefix, and the reference bucket is opened through a client that has no write
methods called on it at all. A bug that builds a wrong key becomes a loud
exception instead of a stray object in someone else's bucket.

Global variables:
    WRITABLE_BUCKET / WRITABLE_PREFIX: the single allowed write target.
    READABLE_BUCKETS: buckets this project may read from.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from axory.config import settings
from axory.logging_setup import get_logger

log = get_logger("axory.s3io")

WRITABLE_BUCKET = settings.bucket
WRITABLE_PREFIX = "fake/"
READABLE_BUCKETS = frozenset({settings.bucket, settings.ref_bucket})

_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[int, "boto3.client"] = {}

_RETRYABLE = ("RequestTimeout", "SlowDown", "InternalError", "ServiceUnavailable",
              "503", "500", "RequestTimeTooSkewed")


class ScopeViolation(RuntimeError):
    """Raised when a call would touch a bucket or prefix outside the mandate."""


def _check_read(bucket: str) -> None:
    if bucket not in READABLE_BUCKETS:
        raise ScopeViolation(
            f"read from s3://{bucket} is not permitted; "
            f"allowed: {sorted(READABLE_BUCKETS)}"
        )


def _check_write(bucket: str, key: str) -> None:
    if bucket != WRITABLE_BUCKET:
        raise ScopeViolation(
            f"write to s3://{bucket} is not permitted; only s3://{WRITABLE_BUCKET}"
        )
    if not key.startswith(WRITABLE_PREFIX):
        raise ScopeViolation(
            f"write to s3://{bucket}/{key} is outside the permitted "
            f"'{WRITABLE_PREFIX}' prefix"
        )


def client() -> "boto3.client":
    """Thread-local S3 client.

    boto3 clients are not documented as thread-safe for all operations, and this
    pipeline uploads from a 16-thread pool, so each thread gets its own.
    Credentials come from the shared credentials file — `config.load_environment`
    deliberately strips the stale AWS keys out of the environment first.
    """
    key = threading.get_ident()
    existing = _CLIENTS.get(key)
    if existing is not None:
        return existing
    with _CLIENT_LOCK:
        existing = _CLIENTS.get(key)
        if existing is None:
            existing = boto3.client(
                "s3",
                region_name=settings.region,
                config=Config(
                    retries={"max_attempts": 8, "mode": "adaptive"},
                    max_pool_connections=max(32, settings.upload_workers * 2),
                    connect_timeout=15,
                    read_timeout=120,
                ),
            )
            _CLIENTS[key] = existing
        return existing


def put_file(local: Path, key: str, *, bucket: str = "", extra: Optional[dict] = None) -> int:
    """Upload one file. Returns its size in bytes."""
    bucket = bucket or WRITABLE_BUCKET
    _check_write(bucket, key)
    size = local.stat().st_size
    client().upload_file(str(local), bucket, key, ExtraArgs=extra or None)
    log.debug("put s3://%s/%s (%d bytes)", bucket, key, size)
    return size


def put_bytes(payload: bytes, key: str, *, bucket: str = "", content_type: str = "") -> int:
    bucket = bucket or WRITABLE_BUCKET
    _check_write(bucket, key)
    kwargs = {"Bucket": bucket, "Key": key, "Body": payload}
    if content_type:
        kwargs["ContentType"] = content_type
    client().put_object(**kwargs)
    log.debug("put s3://%s/%s (%d bytes, inline)", bucket, key, len(payload))
    return len(payload)


def get_bytes(bucket: str, key: str) -> bytes:
    _check_read(bucket)
    response = client().get_object(Bucket=bucket, Key=key)
    return response["Body"].read()


def download(bucket: str, key: str, local: Path) -> Path:
    _check_read(bucket)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".part")
    client().download_file(bucket, key, str(tmp))
    tmp.replace(local)
    return local


def head(bucket: str, key: str) -> Optional[dict]:
    """Object metadata, or None when it does not exist."""
    _check_read(bucket)
    try:
        return client().head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def exists(bucket: str, key: str) -> bool:
    return head(bucket, key) is not None


def delete(key: str, *, bucket: str = "") -> None:
    bucket = bucket or WRITABLE_BUCKET
    _check_write(bucket, key)
    client().delete_object(Bucket=bucket, Key=key)
    log.debug("deleted s3://%s/%s", bucket, key)


def list_keys(
    bucket: str, prefix: str, *, limit: int = 0, suffixes: tuple[str, ...] = ()
) -> Iterator[str]:
    """Page through object keys under a prefix."""
    _check_read(bucket)
    paginator = client().get_paginator("list_objects_v2")
    count = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", ()):
            key = item["Key"]
            if suffixes and not key.endswith(suffixes):
                continue
            yield key
            count += 1
            if limit and count >= limit:
                return


def list_prefixes(bucket: str, prefix: str) -> list[str]:
    """The immediate 'directory' names under a prefix."""
    _check_read(bucket)
    paginator = client().get_paginator("list_objects_v2")
    names: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        for item in page.get("CommonPrefixes", ()):
            names.append(item["Prefix"][len(prefix):].rstrip("/"))
    return names


def with_retry(fn, *args, attempts: int = 5, **kwargs):
    """Retry an S3 call through transient errors with exponential back-off.

    boto3's own adaptive retries cover most of this; the extra layer catches the
    cases it gives up on, because a multi-day unattended run must not die on one
    503 from a bucket in another region.
    """
    delay = 1.0
    last: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except ScopeViolation:
            raise  # never retry a policy violation
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code not in _RETRYABLE and not code.startswith("5"):
                raise
            last = exc
        except (OSError, ConnectionError) as exc:
            last = exc
        if attempt < attempts:
            log.warning("S3 call failed (attempt %d/%d): %s", attempt, attempts, last)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise last  # type: ignore[misc]


def check_access() -> dict[str, str]:
    """Verify at start-up that we can write where we must and read what we need.

    Failing here costs seconds; failing after the first model has generated
    10,000 clips costs hours of GPU time and a full disk.
    """
    results: dict[str, str] = {}
    probe_key = f"{settings.prefix}/.access-probe"
    try:
        put_bytes(b"axory access probe\n", probe_key, content_type="text/plain")
        delete(probe_key)
        results["write"] = "ok"
    except Exception as exc:
        results["write"] = f"FAILED: {type(exc).__name__}: {exc}"
    try:
        next(list_keys(settings.ref_bucket, "real/en/", limit=1))
        results["reference_read"] = "ok"
    except StopIteration:
        results["reference_read"] = "FAILED: reference bucket returned no objects"
    except Exception as exc:
        results["reference_read"] = f"FAILED: {type(exc).__name__}: {exc}"
    for name, outcome in results.items():
        (log.info if outcome == "ok" else log.error)("S3 %s access: %s", name, outcome)
    return results
