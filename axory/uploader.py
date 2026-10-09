"""Move finished clips to object storage (S3 or Azure, see `s3io`) immediately and free the disk behind them.

The volume is 250 GB and a full run produces roughly 590 GB of audio, so audio
cannot accumulate: a clip is uploaded, confirmed in the ledger, and the local
file deleted, continuously, while generation is still running. The upload pool
runs on background threads so a GPU never waits on the network.

Metadata follows the reference bucket exactly. The MLAAD `fake/` tree uses a
ten-column pipe-delimited `meta.csv`:

    path|original_file|language|is_original_language|duration|training_data|
    model_name|architecture|transcript|reference_speaker

We write the same ten columns, into `metadata.csv` as the operator asked. There
is no `speaker_similarity` column in the reference format, so none is written.

Rejected clips are not deleted — the operator was explicit that they go to
`_rejected/` "with the associated metadata on why each failed". They get the
same ten columns plus `reject_reason` and `reject_detail`, in a parallel tree
under `fake/v1/_rejected/<language>/<model>/`.

Ordering matters for crash-safety: the local file is deleted only *after*
`mark_uploaded` commits. A crash between upload and commit re-uploads one clip;
a crash in the other order would lose it silently.

Global variables:
    META_COLUMNS: the reference bucket's column order, copied verbatim.
"""
from __future__ import annotations

import csv
import io
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from axory import s3io
from axory.config import settings
from axory.ledger import Ledger
from axory.logging_setup import event, get_logger

log = get_logger("axory.uploader")

META_COLUMNS = (
    "path", "original_file", "language", "is_original_language", "duration",
    "training_data", "model_name", "architecture", "transcript", "reference_speaker",
)
REJECT_COLUMNS = META_COLUMNS + ("reject_reason", "reject_detail")

# Flush metadata to S3 at least this often, so a killed run leaves at most this
# much unrecorded rather than an empty metadata file next to 10,000 clips.
_META_FLUSH_SEC = 120.0
_META_FLUSH_ROWS = 250

_CONTENT_TYPE = {"flac": "audio/flac", "wav": "audio/wav", "mp3": "audio/mpeg"}


@dataclass
class ClipRecord:
    """One finished clip, ready to be uploaded and described."""

    clip_id: str
    model_slug: str
    model_name: str
    architecture: str
    language: str
    filename: str
    local_path: Path
    duration_sec: float
    transcript: str
    reference_speaker: str = "default"
    original_file: str = "unknown"
    is_original_language: bool = True
    training_data: str = "['unknown']"
    reject_reason: str = ""
    reject_detail: str = ""

    @property
    def rejected(self) -> bool:
        return bool(self.reject_reason)

    def s3_key(self) -> str:
        base = settings.rejected_prefix if self.rejected else settings.prefix
        return f"{base}/{self.language}/{self.model_slug}/{self.filename}"

    def meta_path(self) -> str:
        # A clip whose synthesis failed outright has no artifact to point at.
        # Writing "-" keeps the row — the operator asked for a recorded reason
        # for every failure — without inventing a key that does not exist.
        if not self.filename:
            return "-"
        base = settings.rejected_prefix if self.rejected else settings.prefix
        return f"./{base}/{self.language}/{self.model_slug}/{self.filename}"

    def meta_row(self) -> list[str]:
        row = [
            self.meta_path(), self.original_file, self.language,
            str(bool(self.is_original_language)), f"{self.duration_sec:.3f}",
            self.training_data, self.model_name, self.architecture,
            # Newlines inside a transcript would corrupt a line-oriented CSV
            # reader even when quoted correctly by some parsers.
            " ".join(self.transcript.split()), self.reference_speaker,
        ]
        if self.rejected:
            row += [self.reject_reason, self.reject_detail]
        return row


class MetadataWriter:
    """Accumulates metadata rows per (language, model) and mirrors them to S3.

    The CSV is kept locally and re-uploaded whole on each flush. Whole-file
    replacement rather than append because S3 has no append, and because a
    single model owns its prefix exclusively — the plan guarantees no two models
    write the same (language, model) directory, so there is no concurrent writer
    to merge with.
    """

    def __init__(self, ledger: Optional[Ledger] = None) -> None:
        self._rows: dict[tuple[str, str, bool], list[list[str]]] = {}
        self._dirty: set[tuple[str, str, bool]] = set()
        self._last_flush = time.time()
        self._lock = threading.Lock()
        self._ledger = ledger

    def _local_path(self, language: str, model_slug: str, rejected: bool) -> Path:
        tree = "_rejected" if rejected else "accepted"
        return (
            settings.staging_dir / "_meta" / tree / language / model_slug /
            settings.metadata_filename
        )

    def add(self, record: ClipRecord) -> None:
        key = (record.language, record.model_slug, record.rejected)
        with self._lock:
            self._rows.setdefault(key, []).append(record.meta_row())
            self._dirty.add(key)
            pending = sum(len(self._rows[k]) for k in self._dirty)
            due = (
                pending >= _META_FLUSH_ROWS
                or time.time() - self._last_flush >= _META_FLUSH_SEC
            )
        if due:
            self.flush()

    def load_existing(self, language: str, model_slug: str, rejected: bool = False) -> int:
        """Re-read a metadata file left by an earlier run so a resume appends.

        Without this, restarting a half-finished model would overwrite the S3
        metadata with only the rows from the new run, orphaning every clip the
        previous run uploaded.
        """
        key = (language, model_slug, rejected)
        path = self._local_path(language, model_slug, rejected)
        rows: list[list[str]] = []
        if not path.is_file():
            remote = (
                f"{settings.rejected_prefix if rejected else settings.prefix}"
                f"/{language}/{model_slug}/{settings.metadata_filename}"
            )
            try:
                payload = s3io.get_bytes(settings.bucket, remote)
            except Exception:
                payload = b""
            if payload:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        if path.is_file():
            # utf-8-sig: some tooling writes a BOM, and a stray BOM turns the
            # first header field into "﻿path" and silently breaks matching.
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle, delimiter=settings.metadata_delimiter)
                for index, row in enumerate(reader):
                    if index == 0 and row and row[0] == "path":
                        continue
                    if row:
                        rows.append(row)
        with self._lock:
            self._rows[key] = rows
        if rows:
            log.info(
                "resumed %d existing metadata rows for %s/%s%s",
                len(rows), language, model_slug, " (rejected)" if rejected else "",
            )
        return len(rows)

    def flush(self, force: bool = False) -> int:
        """Write dirty metadata files locally and upload them. Returns files written."""
        with self._lock:
            targets = list(self._dirty) if (self._dirty or force) else []
            if force:
                targets = list(self._rows)
            snapshot = {key: list(self._rows.get(key, [])) for key in targets}
            self._dirty.clear()
            self._last_flush = time.time()

        written = 0
        for (language, model_slug, rejected), rows in snapshot.items():
            if not rows:
                continue
            columns = REJECT_COLUMNS if rejected else META_COLUMNS
            buffer = io.StringIO()
            writer = csv.writer(
                buffer, delimiter=settings.metadata_delimiter,
                lineterminator="\n", quoting=csv.QUOTE_MINIMAL,
            )
            writer.writerow(columns)
            writer.writerows(rows)
            payload = buffer.getvalue().encode("utf-8")

            local = self._local_path(language, model_slug, rejected)
            local.parent.mkdir(parents=True, exist_ok=True)
            # The temp name carries the thread id because two threads can be
            # flushing the same (language, model) at once — the periodic
            # flusher and a close(force=True), say. With one shared
            # `.csv.tmp` the first `replace` consumes the file and the second
            # raises FileNotFoundError, which surfaced as ten clips marked
            # `failed` with an `upload:` reason. Each flush writes a complete
            # snapshot, so racing renames are harmless once they stop fighting
            # over the same temp path: last writer wins and is still whole.
            tmp = local.with_suffix(f".csv.{threading.get_ident():x}.tmp")
            try:
                tmp.write_bytes(payload)
                tmp.replace(local)
            finally:
                tmp.unlink(missing_ok=True)

            prefix = settings.rejected_prefix if rejected else settings.prefix
            key = f"{prefix}/{language}/{model_slug}/{settings.metadata_filename}"
            try:
                s3io.with_retry(
                    s3io.put_bytes, payload, key, content_type="text/csv"
                )
                written += 1
                log.debug("metadata flushed: %s (%d rows)",
                          s3io.uri(settings.bucket, key), len(rows))
            except Exception as exc:
                log.error("metadata upload failed for %s: %s", key, exc)
                with self._lock:
                    self._dirty.add((language, model_slug, rejected))
        if written:
            event("metadata.flushed", files=written)
        return written


class Uploader:
    """Background upload pool with a bounded queue.

    The queue is bounded on purpose: if S3 falls behind, generation must block
    rather than pile finished clips onto a disk that has no room for them. That
    back-pressure is the difference between a slow run and a dead one.
    """

    def __init__(
        self,
        ledger: Ledger,
        *,
        workers: int = 0,
        metadata: Optional[MetadataWriter] = None,
        delete_after: bool = True,
    ) -> None:
        self.ledger = ledger
        self.metadata = metadata or MetadataWriter(ledger)
        self.delete_after = delete_after
        self.workers = workers or settings.upload_workers
        self._queue: "queue.Queue[Optional[ClipRecord]]" = queue.Queue(
            maxsize=self.workers * 8
        )
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.uploaded = 0
        self.rejected = 0
        self.failed = 0
        self.bytes_sent = 0
        self.seconds_uploaded = 0.0

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "Uploader":
        if self._threads:
            return self
        for index in range(self.workers):
            thread = threading.Thread(
                target=self._run, name=f"upload-{index:02d}", daemon=True
            )
            thread.start()
            self._threads.append(thread)
        log.info("upload pool started with %d workers", self.workers)
        return self

    def submit(self, record: ClipRecord, timeout: float = 300.0) -> None:
        """Hand a clip to the pool, blocking if the queue is full."""
        self._queue.put(record, timeout=timeout)

    def drain(self) -> None:
        """Wait for everything queued so far to finish uploading."""
        self._queue.join()
        self.metadata.flush(force=True)

    def close(self) -> None:
        self.drain()
        self._stop.set()
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join(timeout=30.0)
        self._threads.clear()
        log.info(
            "upload pool closed: %d uploaded, %d rejected, %d failed, %.2f GB, %.1f audio-hours",
            self.uploaded, self.rejected, self.failed,
            self.bytes_sent / 1e9, self.seconds_uploaded / 3600.0,
        )

    def __enter__(self) -> "Uploader":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- worker ------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            try:
                self._upload_one(item)
            except Exception as exc:
                # An upload thread that dies takes its share of throughput with
                # it for the rest of the run; nothing is worth that.
                log.exception("upload worker error on %s: %s", item.filename, exc)
                self.ledger.mark_failed(item.clip_id, f"upload: {exc}"[:500])
                with self._lock:
                    self.failed += 1
            finally:
                self._queue.task_done()

    def _upload_one(self, record: ClipRecord) -> None:
        key = record.s3_key()
        suffix = record.local_path.suffix.lstrip(".").lower()
        extra = {"ContentType": _CONTENT_TYPE.get(suffix, "application/octet-stream")}

        if not record.local_path.is_file():
            log.error("clip file vanished before upload: %s", record.local_path)
            self.ledger.mark_failed(record.clip_id, "local file missing before upload")
            with self._lock:
                self.failed += 1
            return

        size = s3io.with_retry(s3io.put_file, record.local_path, key, extra=extra)

        # Ledger first, disk second: a crash here costs one duplicate upload,
        # whereas deleting first would silently lose the clip.
        if record.rejected:
            self.ledger.mark_rejected(record.clip_id, record.reject_reason, key)
        else:
            self.ledger.mark_uploaded(record.clip_id, key)
        self.metadata.add(record)

        if self.delete_after:
            try:
                record.local_path.unlink()
            except OSError as exc:
                log.warning("could not delete %s after upload: %s", record.local_path, exc)

        with self._lock:
            if record.rejected:
                self.rejected += 1
            else:
                self.uploaded += 1
                self.seconds_uploaded += record.duration_sec
            self.bytes_sent += size
            total = self.uploaded + self.rejected

        if total % 200 == 0:
            log.info(
                "uploaded %d clips (%d rejected), %.2f GB, %.2f audio-hours",
                self.uploaded, self.rejected, self.bytes_sent / 1e9,
                self.seconds_uploaded / 3600.0,
            )
        event(
            "clip.uploaded", clip_id=record.clip_id, key=key, bytes=size,
            duration=round(record.duration_sec, 3), rejected=record.rejected,
            reason=record.reject_reason,
        )

    def record_failure(self, record: ClipRecord) -> None:
        """Log a clip that produced no audio at all, without an upload.

        Synthesis failures have nothing to put in S3, but the operator asked for
        every failure to carry its reason, so the row still goes into the
        rejected metadata with a "-" path. Called directly rather than queued:
        there is no I/O to parallelise and no file to delete.
        """
        self.ledger.mark_failed(record.clip_id, record.reject_detail or record.reject_reason)
        self.metadata.add(record)
        with self._lock:
            self.failed += 1

    @property
    def pending(self) -> int:
        return self._queue.qsize()
