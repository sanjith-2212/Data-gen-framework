"""Crash-proof, resumable state for the whole run.

Hard requirement from the operator: "make this crash proof, if crashes should
start from where it left". A multi-day, 84-model, ~2.4-million-clip run will be
interrupted — by OOM, by a driver reset, by the operator stopping it to grant an
HF licence. Every durable fact therefore lands in SQLite *before* the thing it
describes is acted on, and every write is idempotent so replaying a step after a
crash converges instead of double-counting.

Design notes that matter:

* WAL journalling plus a long `busy_timeout`. Several worker processes and the
  uploader thread pool all write here; WAL lets readers proceed during writes and
  the timeout absorbs the rest instead of raising `database is locked` into the
  middle of a model run.
* `synchronous=NORMAL`, not OFF. OFF loses committed transactions on a power cut,
  which is precisely the case this module exists to survive; FULL costs an fsync
  per clip and we write a lot of clips.
* Clip IDs are deterministic (`model|language|register|seq` hashed), so a
  re-generated clip after a crash overwrites its own row rather than creating a
  duplicate. This is what makes `INSERT OR REPLACE` safe here.
* Accounting of "hours done" is derived from uploaded+validated clip durations,
  never from a running counter, because a counter cannot survive a crash mid
  increment. `hours_done()` is a SUM over rows.

Global variables:
    SCHEMA_VERSION: Bumped when the DDL below changes incompatibly.
    _BUSY_TIMEOUT_MS: How long a writer waits for the lock before erroring.
"""
from __future__ import annotations

import hashlib
import os
import socket
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from axory.config import settings
from axory.logging_setup import event, get_logger

log = get_logger("axory.ledger")

SCHEMA_VERSION = 1
_BUSY_TIMEOUT_MS = 60_000

# Clip lifecycle. Only these values are ever written to clip.status.
CLIP_PLANNED = "planned"        # text claimed, nothing synthesised yet
CLIP_GENERATED = "generated"    # audio on local disk, not yet validated
CLIP_VALIDATED = "validated"    # passed duration/silence checks, awaiting upload
CLIP_UPLOADED = "uploaded"      # in S3, local copy deleted — the terminal success
CLIP_REJECTED = "rejected"      # failed validation; goes to _rejected/ with a reason
CLIP_FAILED = "failed"          # synthesis itself errored

# Model lifecycle.
MODEL_PENDING = "pending"
MODEL_RUNNING = "running"
MODEL_DONE = "done"             # reached its target hours
MODEL_SKIPPED = "skipped"       # no weights / no licence / no usable language
MODEL_BLOCKED = "blocked"       # transient blocker, retry when operator fixes it

_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    host       TEXT,
    pid        INTEGER,
    note       TEXT
);

CREATE TABLE IF NOT EXISTS models (
    slug         TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    target_hours REAL NOT NULL DEFAULT 0,
    framework    TEXT,
    status       TEXT NOT NULL DEFAULT 'pending',
    reason       TEXT,
    updated_at   REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS slices (
    slice_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    model_slug  TEXT NOT NULL,
    language    TEXT NOT NULL,
    register    TEXT NOT NULL,
    word_start  INTEGER NOT NULL,
    word_end    INTEGER NOT NULL,
    word_count  INTEGER NOT NULL,
    words_done  INTEGER NOT NULL DEFAULT 0,
    next_seq    INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'pending',
    reason      TEXT,
    UNIQUE (model_slug, language, register)
);

CREATE TABLE IF NOT EXISTS clips (
    clip_id      TEXT PRIMARY KEY,
    model_slug   TEXT NOT NULL,
    language     TEXT NOT NULL,
    register     TEXT NOT NULL,
    slice_id     INTEGER,
    seq          INTEGER NOT NULL,
    filename     TEXT,
    text         TEXT NOT NULL,
    text_sha1    TEXT NOT NULL,
    word_count   INTEGER NOT NULL DEFAULT 0,
    source_ref   TEXT,
    ref_speaker  TEXT,
    duration_sec REAL NOT NULL DEFAULT 0,
    sample_rate  INTEGER NOT NULL DEFAULT 0,
    local_path   TEXT,
    s3_key       TEXT,
    status       TEXT NOT NULL DEFAULT 'planned',
    reason       TEXT,
    attempts     INTEGER NOT NULL DEFAULT 0,
    created_at   REAL NOT NULL DEFAULT 0,
    updated_at   REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_clips_model_status ON clips (model_slug, status);
CREATE INDEX IF NOT EXISTS idx_clips_status      ON clips (status);
CREATE INDEX IF NOT EXISTS idx_clips_lang_model  ON clips (language, model_slug);
CREATE UNIQUE INDEX IF NOT EXISTS idx_clips_text_model
    ON clips (model_slug, language, text_sha1);

CREATE TABLE IF NOT EXISTS pools (
    language      TEXT NOT NULL,
    register      TEXT NOT NULL,
    path          TEXT,
    total_words   INTEGER NOT NULL DEFAULT 0,
    total_lines   INTEGER NOT NULL DEFAULT 0,
    sources       TEXT,
    status        TEXT NOT NULL DEFAULT 'pending',
    reason        TEXT,
    built_at      REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (language, register)
);

CREATE TABLE IF NOT EXISTS skips (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    kind     TEXT NOT NULL,
    subject  TEXT NOT NULL,
    reason   TEXT NOT NULL,
    at       REAL NOT NULL,
    UNIQUE (kind, subject)
);

CREATE TABLE IF NOT EXISTS probe_results (
    model_slug   TEXT PRIMARY KEY,
    instances    INTEGER NOT NULL DEFAULT 1,
    batch_size   INTEGER NOT NULL DEFAULT 1,
    rtf          REAL NOT NULL DEFAULT 0,
    vram_mb      INTEGER NOT NULL DEFAULT 0,
    notes        TEXT,
    measured_at  REAL NOT NULL DEFAULT 0
);
"""


def clip_id_for(model_slug: str, language: str, register: str, seq: int) -> str:
    """Deterministic clip identity, so a retry after a crash reuses the row."""
    raw = f"{model_slug}|{language}|{register}|{seq}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:20]


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


class Ledger:
    """Thin, explicit wrapper over the SQLite state file.

    One instance per process is plenty; the connection is guarded by a lock and
    SQLite's own WAL handles cross-process coordination.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path or settings.ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path), timeout=_BUSY_TIMEOUT_MS / 1000.0, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._migrate()

    # ---- plumbing ----------------------------------------------------------

    def _configure(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        # NORMAL, deliberately: see module docstring.
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    def _migrate(self) -> None:
        with self.write() as cur:
            cur.executescript(_DDL)
            cur.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        log.debug("ledger ready path=%s schema=%d", self.path, SCHEMA_VERSION)

    @contextmanager
    def write(self) -> Iterator[sqlite3.Cursor]:
        """Serialized write transaction with a bounded retry on lock contention."""
        with self._lock:
            for attempt in range(6):
                try:
                    cur = self._conn.cursor()
                    try:
                        yield cur
                        self._conn.commit()
                    except Exception:
                        self._conn.rollback()
                        raise
                    finally:
                        cur.close()
                    return
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower() or attempt == 5:
                        raise
                    sleep_for = 0.25 * (2 ** attempt)
                    log.warning("ledger busy (%s); retry %d in %.2fs", exc, attempt + 1, sleep_for)
                    time.sleep(sleep_for)

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            try:
                return cur.fetchall()
            finally:
                cur.close()

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> Optional[sqlite3.Row]:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- runs --------------------------------------------------------------

    def start_run(self, run_id: str, note: str = "") -> None:
        with self.write() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO runs (run_id, started_at, host, pid, note) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, time.time(), socket.gethostname(), os.getpid(), note),
            )
        event("run.started", run_id=run_id, note=note)

    # ---- models ------------------------------------------------------------

    def upsert_model(
        self, slug: str, display_name: str, target_hours: float, framework: str
    ) -> None:
        """Register a model without clobbering progress on a resume."""
        with self.write() as cur:
            cur.execute(
                "INSERT INTO models (slug, display_name, target_hours, framework, status, updated_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?) "
                "ON CONFLICT(slug) DO UPDATE SET "
                "  display_name=excluded.display_name, "
                "  target_hours=excluded.target_hours, "
                "  framework=excluded.framework, "
                "  updated_at=excluded.updated_at",
                (slug, display_name, float(target_hours), framework, time.time()),
            )

    def set_model_status(self, slug: str, status: str, reason: str = "") -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE models SET status=?, reason=?, updated_at=? WHERE slug=?",
                (status, reason, time.time(), slug),
            )
        event("model.status", model=slug, status=status, reason=reason)

    def model_status(self, slug: str) -> str:
        row = self.query_one("SELECT status FROM models WHERE slug=?", (slug,))
        return row["status"] if row else MODEL_PENDING

    def models(self, status: Optional[str] = None) -> list[sqlite3.Row]:
        if status:
            return self.query("SELECT * FROM models WHERE status=? ORDER BY slug", (status,))
        return self.query("SELECT * FROM models ORDER BY slug")

    # ---- slices ------------------------------------------------------------

    def upsert_slice(
        self,
        model_slug: str,
        language: str,
        register: str,
        word_start: int,
        word_end: int,
        word_count: int,
    ) -> int:
        with self.write() as cur:
            cur.execute(
                "INSERT INTO slices (model_slug, language, register, word_start, word_end, word_count) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(model_slug, language, register) DO UPDATE SET "
                "  word_start=excluded.word_start, "
                "  word_end=excluded.word_end, "
                "  word_count=excluded.word_count",
                (model_slug, language, register, word_start, word_end, word_count),
            )
        row = self.query_one(
            "SELECT slice_id FROM slices WHERE model_slug=? AND language=? AND register=?",
            (model_slug, language, register),
        )
        return int(row["slice_id"]) if row else -1

    def slices_for(self, model_slug: str) -> list[sqlite3.Row]:
        return self.query(
            "SELECT * FROM slices WHERE model_slug=? ORDER BY language, register",
            (model_slug,),
        )

    def next_seq(self, model_slug: str, language: str, register: str) -> int:
        """Reserve the next clip sequence number for a slice, atomically.

        Handing out sequence numbers from the database rather than from an
        in-memory counter is what lets a restarted process pick up where the
        dead one stopped without colliding on clip_id.
        """
        with self.write() as cur:
            cur.execute(
                "UPDATE slices SET next_seq = next_seq + 1 "
                "WHERE model_slug=? AND language=? AND register=?",
                (model_slug, language, register),
            )
            cur.execute(
                "SELECT next_seq FROM slices WHERE model_slug=? AND language=? AND register=?",
                (model_slug, language, register),
            )
            row = cur.fetchone()
        return int(row["next_seq"]) - 1 if row else 0

    def advance_words(self, model_slug: str, language: str, register: str, words: int) -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE slices SET words_done = words_done + ? "
                "WHERE model_slug=? AND language=? AND register=?",
                (int(words), model_slug, language, register),
            )

    def mark_slice(self, model_slug: str, language: str, register: str, status: str,
                   reason: str = "") -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE slices SET status=?, reason=? "
                "WHERE model_slug=? AND language=? AND register=?",
                (status, reason, model_slug, language, register),
            )

    # ---- clips -------------------------------------------------------------

    def plan_clip(
        self,
        *,
        model_slug: str,
        language: str,
        register: str,
        slice_id: int,
        seq: int,
        text: str,
        word_count: int,
        source_ref: str,
        ref_speaker: str = "",
        filename: str = "",
    ) -> Optional[str]:
        """Record intent to synthesise one clip. Returns the clip_id.

        Returns None if this exact text was already used for this model+language:
        the unique index on (model_slug, language, text_sha1) is the last line of
        defence against a resume replaying text that was already spoken, which
        would put duplicate audio in the dataset.
        """
        cid = clip_id_for(model_slug, language, register, seq)
        now = time.time()
        try:
            with self.write() as cur:
                cur.execute(
                    "INSERT INTO clips (clip_id, model_slug, language, register, slice_id, seq, "
                    " filename, text, text_sha1, word_count, source_ref, ref_speaker, "
                    " status, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(clip_id) DO UPDATE SET "
                    "  text=excluded.text, text_sha1=excluded.text_sha1, "
                    "  filename=excluded.filename, ref_speaker=excluded.ref_speaker, "
                    "  updated_at=excluded.updated_at",
                    (cid, model_slug, language, register, slice_id, seq, filename, text,
                     text_sha1(text), int(word_count), source_ref, ref_speaker,
                     CLIP_PLANNED, now, now),
                )
        except sqlite3.IntegrityError as exc:
            log.debug("duplicate text skipped model=%s lang=%s: %s", model_slug, language, exc)
            return None
        return cid

    def mark_generated(self, clip_id: str, local_path: str, duration_sec: float,
                       sample_rate: int) -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE clips SET status=?, local_path=?, duration_sec=?, sample_rate=?, "
                "attempts=attempts+1, updated_at=? WHERE clip_id=?",
                (CLIP_GENERATED, local_path, float(duration_sec), int(sample_rate),
                 time.time(), clip_id),
            )

    def mark_validated(self, clip_id: str) -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE clips SET status=?, updated_at=? WHERE clip_id=?",
                (CLIP_VALIDATED, time.time(), clip_id),
            )

    def mark_uploaded(self, clip_id: str, s3_key: str) -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE clips SET status=?, s3_key=?, local_path=NULL, updated_at=? "
                "WHERE clip_id=?",
                (CLIP_UPLOADED, s3_key, time.time(), clip_id),
            )

    def mark_rejected(self, clip_id: str, reason: str, s3_key: str = "") -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE clips SET status=?, reason=?, s3_key=?, updated_at=? WHERE clip_id=?",
                (CLIP_REJECTED, reason[:500], s3_key, time.time(), clip_id),
            )
        event("clip.rejected", clip_id=clip_id, reason=reason[:200])

    def mark_failed(self, clip_id: str, reason: str) -> None:
        with self.write() as cur:
            cur.execute(
                "UPDATE clips SET status=?, reason=?, attempts=attempts+1, updated_at=? "
                "WHERE clip_id=?",
                (CLIP_FAILED, reason[:500], time.time(), clip_id),
            )

    def clips_by_status(self, status: str, model_slug: str = "", limit: int = 0) -> list[sqlite3.Row]:
        sql = "SELECT * FROM clips WHERE status=?"
        params: list[Any] = [status]
        if model_slug:
            sql += " AND model_slug=?"
            params.append(model_slug)
        sql += " ORDER BY created_at"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.query(sql, params)

    def used_text_hashes(self, model_slug: str, language: str) -> set[str]:
        rows = self.query(
            "SELECT text_sha1 FROM clips WHERE model_slug=? AND language=?",
            (model_slug, language),
        )
        return {row["text_sha1"] for row in rows}

    # ---- accounting --------------------------------------------------------

    def seconds_done(self, model_slug: str, language: str = "") -> float:
        """Accepted audio seconds. Derived, never incremented — crash-safe.

        Counts everything that passed validation, whether or not the upload has
        landed yet, so a crash between validate and upload does not cause the
        run to overshoot its target by re-earning those seconds.
        """
        sql = (
            "SELECT COALESCE(SUM(duration_sec), 0) AS total FROM clips "
            "WHERE model_slug=? AND status IN (?, ?)"
        )
        params: list[Any] = [model_slug, CLIP_VALIDATED, CLIP_UPLOADED]
        if language:
            sql += " AND language=?"
            params.append(language)
        row = self.query_one(sql, params)
        return float(row["total"]) if row else 0.0

    def hours_done(self, model_slug: str, language: str = "") -> float:
        return self.seconds_done(model_slug, language) / 3600.0

    def target_hours(self, model_slug: str) -> float:
        row = self.query_one("SELECT target_hours FROM models WHERE slug=?", (model_slug,))
        return float(row["target_hours"]) if row else 0.0

    def target_reached(self, model_slug: str) -> bool:
        """The operator's rule 11: stop on reaching target hours."""
        target = self.target_hours(model_slug)
        return target > 0 and self.hours_done(model_slug) >= target

    def counts(self, model_slug: str = "") -> dict[str, int]:
        sql = "SELECT status, COUNT(*) AS n FROM clips"
        params: list[Any] = []
        if model_slug:
            sql += " WHERE model_slug=?"
            params.append(model_slug)
        sql += " GROUP BY status"
        return {row["status"]: int(row["n"]) for row in self.query(sql, params)}

    # ---- pools -------------------------------------------------------------

    def upsert_pool(self, language: str, register: str, *, path: str, total_words: int,
                    total_lines: int, sources: str, status: str, reason: str = "") -> None:
        with self.write() as cur:
            cur.execute(
                "INSERT INTO pools (language, register, path, total_words, total_lines, "
                " sources, status, reason, built_at) VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(language, register) DO UPDATE SET "
                "  path=excluded.path, total_words=excluded.total_words, "
                "  total_lines=excluded.total_lines, sources=excluded.sources, "
                "  status=excluded.status, reason=excluded.reason, built_at=excluded.built_at",
                (language, register, path, int(total_words), int(total_lines), sources,
                 status, reason, time.time()),
            )

    def pool(self, language: str, register: str) -> Optional[sqlite3.Row]:
        return self.query_one(
            "SELECT * FROM pools WHERE language=? AND register=?", (language, register)
        )

    # ---- skips / blockers --------------------------------------------------

    def record_skip(self, kind: str, subject: str, reason: str) -> None:
        """Durable record of everything we did not do, and why.

        The operator asked to be told what got skipped rather than have it
        silently vanish; this table is what the final report is built from.
        """
        with self.write() as cur:
            cur.execute(
                "INSERT INTO skips (kind, subject, reason, at) VALUES (?,?,?,?) "
                "ON CONFLICT(kind, subject) DO UPDATE SET reason=excluded.reason, at=excluded.at",
                (kind, subject, reason[:1000], time.time()),
            )
        # `skip_kind`, not `kind`: `event`'s first positional parameter is
        # itself called `kind`, so passing one as a field is a TypeError rather
        # than an overwrite. This raised for the first time when a model was
        # asked for a language it had no reference audio for, which no run did
        # until generation started covering every planned language.
        event("skip.recorded", skip_kind=kind, subject=subject, reason=reason[:200])

    def skips(self, kind: str = "") -> list[sqlite3.Row]:
        if kind:
            return self.query("SELECT * FROM skips WHERE kind=? ORDER BY at", (kind,))
        return self.query("SELECT * FROM skips ORDER BY kind, at")

    def clear_skip(self, kind: str, subject: str) -> None:
        """Drop a skip so a retry can happen — e.g. after an HF licence is granted."""
        with self.write() as cur:
            cur.execute("DELETE FROM skips WHERE kind=? AND subject=?", (kind, subject))

    # ---- throughput probes -------------------------------------------------

    def save_probe(self, model_slug: str, *, instances: int, batch_size: int, rtf: float,
                   vram_mb: int, notes: str = "") -> None:
        with self.write() as cur:
            cur.execute(
                "INSERT INTO probe_results (model_slug, instances, batch_size, rtf, vram_mb, "
                " notes, measured_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(model_slug) DO UPDATE SET instances=excluded.instances, "
                "  batch_size=excluded.batch_size, rtf=excluded.rtf, vram_mb=excluded.vram_mb, "
                "  notes=excluded.notes, measured_at=excluded.measured_at",
                (model_slug, int(instances), int(batch_size), float(rtf), int(vram_mb),
                 notes, time.time()),
            )

    def probe(self, model_slug: str) -> Optional[sqlite3.Row]:
        return self.query_one("SELECT * FROM probe_results WHERE model_slug=?", (model_slug,))

    # ---- recovery ----------------------------------------------------------

    def recover(self) -> dict[str, int]:
        """Reconcile the database with the filesystem after an unclean stop.

        Clips recorded as generated/validated point at a local file. If the file
        is gone — staged output cleared by the disk guard, or a partial write
        lost — the row is a lie, so it goes back to `planned` to be redone. A row
        left mid-generation with no path is likewise reset.
        """
        reset_missing = 0
        reset_stuck = 0
        rows = self.query(
            "SELECT clip_id, local_path FROM clips WHERE status IN (?, ?)",
            (CLIP_GENERATED, CLIP_VALIDATED),
        )
        for row in rows:
            path = row["local_path"]
            if not path or not Path(path).is_file():
                with self.write() as cur:
                    cur.execute(
                        "UPDATE clips SET status=?, local_path=NULL, updated_at=? WHERE clip_id=?",
                        (CLIP_PLANNED, time.time(), row["clip_id"]),
                    )
                reset_missing += 1

        with self.write() as cur:
            cur.execute(
                "UPDATE models SET status=? WHERE status=?", (MODEL_PENDING, MODEL_RUNNING)
            )
            reset_stuck = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

        summary = {"clips_reset": reset_missing, "models_reset": reset_stuck}
        log.info("ledger recovery: %s", summary)
        event("ledger.recovered", **summary)
        return summary
