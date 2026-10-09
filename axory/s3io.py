"""Object storage access (S3 or Azure Blob), with the write scope enforced in code.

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

BACKENDS. The same functions serve AWS S3 and Azure Blob Storage, selected by
`settings.storage_backend` (`AXORY_STORAGE=s3|azure`). On Azure the S3 bucket
name is used as the container name and keys are unchanged, so the dataset lands
at the same path in either store and every caller — uploader, metadata writer,
reference fetcher — is backend-agnostic. The scope checks run before either
backend is touched, so the write mandate is enforced identically on both.

Global variables:
    WRITABLE_BUCKET / WRITABLE_PREFIX: the single allowed write target.
    READABLE_BUCKETS: buckets this project may read from.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator, Optional


from axory.config import settings
from axory.logging_setup import get_logger

log = get_logger("axory.s3io")

WRITABLE_BUCKET = settings.bucket
WRITABLE_PREFIX = "fake/"
READABLE_BUCKETS = frozenset({settings.bucket, settings.ref_bucket})

_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[tuple[str, int], object] = {}

_RETRYABLE = ("RequestTimeout", "SlowDown", "InternalError", "ServiceUnavailable",
              "503", "500", "RequestTimeTooSkewed", "ServerBusy", "OperationTimedOut",
              "429")


class ScopeViolation(RuntimeError):
    """Raised when a call would touch a bucket or prefix outside the mandate."""


def uri(bucket: str, key: str) -> str:
    return settings.object_uri(bucket, key)


def _check_read(bucket: str) -> None:
    if bucket not in READABLE_BUCKETS:
        raise ScopeViolation(
            f"read from {uri(bucket, '')} is not permitted; "
            f"allowed: {sorted(READABLE_BUCKETS)}"
        )


def _check_write(bucket: str, key: str) -> None:
    if bucket != WRITABLE_BUCKET:
        raise ScopeViolation(
            f"write to {uri(bucket, '')} is not permitted; only {WRITABLE_BUCKET}"
        )
    if not key.startswith(WRITABLE_PREFIX) or ".." in key.split("/"):
        raise ScopeViolation(
            f"write to {uri(bucket, key)} is outside the permitted "
            f"'{WRITABLE_PREFIX}' prefix"
        )


def _thread_client(kind: str, factory):
    """One client per (backend, thread); neither SDK promises more than that."""
    key = (kind, threading.get_ident())
    existing = _CLIENTS.get(key)
    if existing is not None:
        return existing
    with _CLIENT_LOCK:
        existing = _CLIENTS.get(key)
        if existing is None:
            existing = factory()
            _CLIENTS[key] = existing
        return existing


# ---------------------------------------------------------------------------
# AWS S3
# ---------------------------------------------------------------------------


class _S3:
    """boto3 implementation. Credentials come from the shared credentials file —
    `config.load_environment` deliberately strips the stale AWS keys first."""

    name = "s3"

    @staticmethod
    def client():
        def make():
            import boto3
            from botocore.config import Config

            return boto3.client(
                "s3",
                region_name=settings.region,
                config=Config(
                    retries={"max_attempts": 8, "mode": "adaptive"},
                    max_pool_connections=max(32, settings.upload_workers * 2),
                    connect_timeout=15,
                    read_timeout=120,
                ),
            )
        return _thread_client("s3", make)

    def put_file(self, local: Path, bucket: str, key: str, content_type: str) -> None:
        extra = {"ContentType": content_type} if content_type else None
        self.client().upload_file(str(local), bucket, key, ExtraArgs=extra)

    def put_bytes(self, payload: bytes, bucket: str, key: str, content_type: str) -> None:
        kwargs = {"Bucket": bucket, "Key": key, "Body": payload}
        if content_type:
            kwargs["ContentType"] = content_type
        self.client().put_object(**kwargs)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        return self.client().get_object(Bucket=bucket, Key=key)["Body"].read()

    def download(self, bucket: str, key: str, local: Path) -> None:
        self.client().download_file(bucket, key, str(local))

    def head(self, bucket: str, key: str) -> Optional[dict]:
        from botocore.exceptions import ClientError

        try:
            return self.client().head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def delete(self, bucket: str, key: str) -> None:
        self.client().delete_object(Bucket=bucket, Key=key)

    def list_keys(self, bucket: str, prefix: str) -> Iterator[str]:
        paginator = self.client().get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Contents", ()):
                yield item["Key"]

    def list_prefixes(self, bucket: str, prefix: str) -> Iterator[str]:
        paginator = self.client().get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
            for item in page.get("CommonPrefixes", ()):
                yield item["Prefix"]

    @staticmethod
    def retryable(exc: BaseException) -> Optional[bool]:
        try:
            from botocore.exceptions import ClientError
        except ImportError:
            return None
        if isinstance(exc, ClientError):
            code = str(exc.response.get("Error", {}).get("Code", ""))
            return code in _RETRYABLE or code.startswith("5")
        return None


# ---------------------------------------------------------------------------
# Azure Blob Storage
# ---------------------------------------------------------------------------

# Block size for uploads. Clips are 50-500 KB so almost every upload is a single
# Put Blob; metadata files and the odd long clip go up in 8 MB blocks.
_AZURE_BLOCK = 8 * 1024 * 1024


class _Azure:
    """azure-storage-blob implementation, authenticated with an account SAS.

    The container is the S3 bucket name, so keys and paths are unchanged.
    """

    name = "azure"

    @staticmethod
    def service():
        def make():
            from azure.storage.blob import BlobServiceClient

            if not settings.azure_account or not settings.azure_sas_token:
                raise RuntimeError(
                    "AXORY_STORAGE=azure but AZURE_STORAGE_ACCOUNT / "
                    "AZURE_STORAGE_SAS_TOKEN are not set (see ~/.azure_sas_info)"
                )
            return BlobServiceClient(
                account_url=f"https://{settings.azure_account}.blob.core.windows.net",
                credential=settings.azure_sas_token,
                max_single_put_size=_AZURE_BLOCK,
                max_block_size=_AZURE_BLOCK,
                connection_timeout=15,
                read_timeout=120,
                retry_total=8,
            )
        return _thread_client("azure", make)

    def _blob(self, bucket: str, key: str):
        return self.service().get_blob_client(container=bucket, blob=key)

    def _container(self, bucket: str):
        return self.service().get_container_client(bucket)

    def put_file(self, local: Path, bucket: str, key: str, content_type: str) -> None:
        from azure.storage.blob import ContentSettings

        settings_ = ContentSettings(content_type=content_type) if content_type else None
        with local.open("rb") as handle:
            self._blob(bucket, key).upload_blob(
                handle, overwrite=True, content_settings=settings_,
                max_concurrency=2,
            )

    def put_bytes(self, payload: bytes, bucket: str, key: str, content_type: str) -> None:
        from azure.storage.blob import ContentSettings

        settings_ = ContentSettings(content_type=content_type) if content_type else None
        self._blob(bucket, key).upload_blob(
            payload, overwrite=True, content_settings=settings_,
        )

    def get_bytes(self, bucket: str, key: str) -> bytes:
        return self._blob(bucket, key).download_blob(max_concurrency=4).readall()

    def download(self, bucket: str, key: str, local: Path) -> None:
        with local.open("wb") as handle:
            self._blob(bucket, key).download_blob(max_concurrency=4).readinto(handle)

    def head(self, bucket: str, key: str) -> Optional[dict]:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            props = self._blob(bucket, key).get_blob_properties()
        except ResourceNotFoundError:
            return None
        return {
            "ContentLength": props.size,
            "ContentType": getattr(props.content_settings, "content_type", ""),
            "LastModified": props.last_modified,
            "ETag": props.etag,
        }

    def delete(self, bucket: str, key: str) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self._blob(bucket, key).delete_blob()
        except ResourceNotFoundError:
            pass  # S3 delete is idempotent too

    def list_keys(self, bucket: str, prefix: str) -> Iterator[str]:
        for item in self._container(bucket).list_blobs(name_starts_with=prefix):
            yield item.name

    def list_prefixes(self, bucket: str, prefix: str) -> Iterator[str]:
        for item in self._container(bucket).walk_blobs(name_starts_with=prefix, delimiter="/"):
            name = item.name
            if name.endswith("/"):
                yield name

    @staticmethod
    def retryable(exc: BaseException) -> Optional[bool]:
        try:
            from azure.core.exceptions import (
                HttpResponseError, ServiceRequestError, ServiceResponseError,
            )
        except ImportError:
            return None
        if isinstance(exc, (ServiceRequestError, ServiceResponseError)):
            return True
        if isinstance(exc, HttpResponseError):
            status = int(getattr(exc, "status_code", 0) or 0)
            code = str(getattr(exc, "error_code", "") or "")
            return status == 429 or status >= 500 or code in _RETRYABLE
        return None


_BACKENDS = {"s3": _S3(), "azure": _Azure()}


def backend():
    try:
        return _BACKENDS[settings.storage_backend]
    except KeyError:
        raise RuntimeError(
            f"unknown AXORY_STORAGE={settings.storage_backend!r}; use s3 or azure"
        ) from None


def client():
    """The raw S3 client. Kept for callers that predate the Azure backend."""
    return _S3.client()


# ---------------------------------------------------------------------------
# Public API — scope-checked, backend-agnostic
# ---------------------------------------------------------------------------


def put_file(local: Path, key: str, *, bucket: str = "", extra: Optional[dict] = None) -> int:
    """Upload one file. Returns its size in bytes."""
    bucket = bucket or WRITABLE_BUCKET
    _check_write(bucket, key)
    size = local.stat().st_size
    backend().put_file(local, bucket, key, (extra or {}).get("ContentType", ""))
    log.debug("put %s (%d bytes)", uri(bucket, key), size)
    return size


def put_bytes(payload: bytes, key: str, *, bucket: str = "", content_type: str = "") -> int:
    bucket = bucket or WRITABLE_BUCKET
    _check_write(bucket, key)
    backend().put_bytes(payload, bucket, key, content_type)
    log.debug("put %s (%d bytes, inline)", uri(bucket, key), len(payload))
    return len(payload)


def get_bytes(bucket: str, key: str) -> bytes:
    _check_read(bucket)
    return backend().get_bytes(bucket, key)


def download(bucket: str, key: str, local: Path) -> Path:
    _check_read(bucket)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".part")
    try:
        backend().download(bucket, key, tmp)
        tmp.replace(local)
    finally:
        tmp.unlink(missing_ok=True)
    return local


def head(bucket: str, key: str) -> Optional[dict]:
    """Object metadata, or None when it does not exist."""
    _check_read(bucket)
    return backend().head(bucket, key)


def exists(bucket: str, key: str) -> bool:
    return head(bucket, key) is not None


def delete(key: str, *, bucket: str = "") -> None:
    bucket = bucket or WRITABLE_BUCKET
    _check_write(bucket, key)
    backend().delete(bucket, key)
    log.debug("deleted %s", uri(bucket, key))


def list_keys(
    bucket: str, prefix: str, *, limit: int = 0, suffixes: tuple[str, ...] = ()
) -> Iterator[str]:
    """Page through object keys under a prefix."""
    _check_read(bucket)
    count = 0
    for key in backend().list_keys(bucket, prefix):
        if suffixes and not key.endswith(suffixes):
            continue
        yield key
        count += 1
        if limit and count >= limit:
            return


def list_prefixes(bucket: str, prefix: str) -> list[str]:
    """The immediate 'directory' names under a prefix."""
    _check_read(bucket)
    return [p[len(prefix):].rstrip("/") for p in backend().list_prefixes(bucket, prefix)]


def with_retry(fn, *args, attempts: int = 5, **kwargs):
    """Retry a storage call through transient errors with exponential back-off.

    Both SDKs retry internally; the extra layer catches the cases they give up
    on, because a multi-day unattended run must not die on one 503.
    """
    delay = 1.0
    last: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except ScopeViolation:
            raise  # never retry a policy violation
        except (OSError, ConnectionError) as exc:
            last = exc
        except Exception as exc:
            verdict = _S3.retryable(exc)
            if verdict is None:
                verdict = _Azure.retryable(exc)
            if not verdict:
                raise
            last = exc
        if attempt < attempts:
            log.warning("storage call failed (attempt %d/%d): %s", attempt, attempts, last)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise last  # type: ignore[misc]


def check_access() -> dict[str, str]:
    """Verify at start-up that we can write where we must and read what we need.

    Failing here costs seconds; failing after the first model has generated
    10,000 clips costs hours of GPU time and a full disk.
    """
    results: dict[str, str] = {}
    # A fixed key, overwritten on every check, so repeated checks leave at most
    # one object behind. The Azure SAS this project runs with grants write but
    # not delete (`sp` has no `d`), and the dataset never needs to delete
    # anything, so a refused delete is reported but does not fail the check.
    probe_key = f"{settings.prefix}/_axory_probe/test.txt"
    try:
        put_bytes(b"axory access probe\n", probe_key, content_type="text/plain")
        results["write"] = "ok"
        try:
            delete(probe_key)
        except Exception as exc:
            log.info("probe left at %s (delete not permitted: %s)",
                     uri(settings.bucket, probe_key), type(exc).__name__)
    except Exception as exc:
        results["write"] = f"FAILED: {type(exc).__name__}: {exc}"
    try:
        ref_prefix = f"{settings.ref_prefixes[0]}/" if settings.ref_prefixes else ""
        next(list_keys(settings.ref_bucket, ref_prefix, limit=1))
        results["reference_read"] = "ok"
    except StopIteration:
        results["reference_read"] = "FAILED: reference bucket returned no objects"
    except Exception as exc:
        results["reference_read"] = f"FAILED: {type(exc).__name__}: {exc}"
    for name, outcome in results.items():
        (log.info if outcome == "ok" else log.error)(
            "%s %s access: %s", settings.storage_backend, name, outcome)
    return results
