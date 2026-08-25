"""SQLite-backed registry: sources, transcripts, jobs, samples, pipeline_runs.

POC stand-in for DynamoDB + SQS (see docs/pipeline-architecture.html §7). One file,
ACID transactions, atomic job claiming via a single UPDATE ... RETURNING statement so
two workers can never claim the same job. The five tables here are a 1:1 match for
"model registry / transcripts / generation jobs / audio samples / pipeline runs" —
migrating to DynamoDB later is a data export, not a schema redesign.

Global variables:
    DB_PATH: SQLite file location, from PIPELINE_DB_PATH (default
        ./pipeline.db).
    SCHEMA: The full DDL for all five tables, executed on every connect so a
        fresh checkout bootstraps itself.

    Retry policy — transient errors back off briefly, permanent errors never
    retry, and a source failing too often pauses itself rather than grinding:
      BACKOFF_BASE_SECONDS: First retry delay, doubled per attempt.
      BACKOFF_MAX_SECONDS: Ceiling on that backoff.
      CIRCUIT_BREAKER_WINDOW: How many recent jobs the failure rate looks at.
      CIRCUIT_BREAKER_THRESHOLD: Failure fraction over that window that trips
        the breaker and pauses the source.

This module defines no classes; it is a function-level API over the database.
"""
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
import uuid
from contextlib import contextmanager
from typing import Optional, Sequence

from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("PIPELINE_DB_PATH", "./pipeline.db")

# Retry policy (see docs/pipeline-architecture.html §"confirm before coding"):
# transient errors get a short capped backoff; permanent errors never retry;
# a source with too high a recent failure rate auto-pauses instead of grinding.
BACKOFF_BASE_SECONDS = 2
BACKOFF_MAX_SECONDS = 8
CIRCUIT_BREAKER_WINDOW = 20
CIRCUIT_BREAKER_THRESHOLD = 0.30

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id           TEXT PRIMARY KEY,
    -- 'public_spoof_corpus' is a reserved value: no seed/adapter code currently
    -- creates a source with this source_type. Kept for a possible future
    -- ingest of a pre-existing spoof-labeled corpus; not dead by mistake.
    source_type          TEXT NOT NULL CHECK(source_type IN ('tts_model','real_corpus','public_spoof_corpus')),
    data_class           TEXT NOT NULL CHECK(data_class IN ('bonafide','synthetic')),
    name                 TEXT NOT NULL,
    adapter_key          TEXT NOT NULL,
    provider             TEXT,
    source_url           TEXT,
    repo_commit          TEXT,
    license_name         TEXT,
    commercial_use_ok    INTEGER NOT NULL DEFAULT 0,
    languages            TEXT NOT NULL DEFAULT '[]',
    speakers_supported   TEXT NOT NULL DEFAULT '[]',
    voice_cloning        INTEGER NOT NULL DEFAULT 0,
    input_format         TEXT,
    output_format        TEXT,
    hardware_req         TEXT,
    install_notes        TEXT,
    hosting              TEXT CHECK(hosting IN ('self_hosted','api') OR hosting IS NULL),
    status               TEXT NOT NULL DEFAULT 'discovered'
                          CHECK(status IN ('discovered','approved','integrated','failed','deprecated','paused')),
    max_retries          INTEGER NOT NULL DEFAULT 2,
    last_checked_at      TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

-- human_reviewed / pii_check / similarity_score below are schema-anticipated
-- for a future milestone (real PII scanning, human QA, duplicate/similarity
-- scoring) but no code path currently writes to them — they stay at their
-- defaults forever today. Not a bug: this is the same deliberate "not built
-- yet, not half-built either" stance validator.py takes on ASR-based
-- transcript verification. Don't infer any check happened just because a
-- column exists for it.
CREATE TABLE IF NOT EXISTS transcripts (
    transcript_id        TEXT PRIMARY KEY,
    text                 TEXT NOT NULL,
    language             TEXT NOT NULL,
    language_code        TEXT,
    script               TEXT,
    domain               TEXT,
    scenario             TEXT,
    emotion              TEXT,
    speaking_style       TEXT,
    word_count           INTEGER NOT NULL,
    char_count           INTEGER NOT NULL,
    gen_model            TEXT,
    prompt_version       TEXT,
    human_reviewed       INTEGER NOT NULL DEFAULT 0,
    pii_check            TEXT NOT NULL DEFAULT 'unchecked' CHECK(pii_check IN ('unchecked','clean','flagged')),
    similarity_score     REAL,
    utterance_kind       TEXT NOT NULL DEFAULT 'normal',
    speech_variant       TEXT,
    created_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id               TEXT PRIMARY KEY,
    started_at           TEXT NOT NULL,
    ended_at             TEXT,
    status               TEXT NOT NULL DEFAULT 'running' CHECK(status IN ('running','completed','failed','cancelled')),
    triggered_by         TEXT,
    notes                TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id               TEXT PRIMARY KEY,
    pipeline_run_id      TEXT REFERENCES pipeline_runs(run_id),
    source_id            TEXT NOT NULL REFERENCES sources(source_id),
    transcript_id        TEXT NOT NULL REFERENCES transcripts(transcript_id),
    voice_id             TEXT,
    generation_config    TEXT NOT NULL DEFAULT '{}',
    status               TEXT NOT NULL DEFAULT 'pending'
                          CHECK(status IN ('pending','claimed','running','succeeded','failed','quarantined','cancelled')),
    retry_count          INTEGER NOT NULL DEFAULT 0,
    next_attempt_at      TEXT,
    worker_id            TEXT,
    error_reason         TEXT,
    error_class          TEXT CHECK(error_class IN ('transient','permanent') OR error_class IS NULL),
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source_id);

CREATE TABLE IF NOT EXISTS samples (
    sample_id                    TEXT PRIMARY KEY,
    job_id                       TEXT NOT NULL REFERENCES jobs(job_id),
    source_id                    TEXT NOT NULL,
    transcript_id                TEXT NOT NULL,
    data_class                   TEXT NOT NULL CHECK(data_class IN ('bonafide','synthetic')),
    s3_raw_uri                   TEXT,
    s3_standardized_uri          TEXT,
    duration                     REAL,
    sample_rate                  INTEGER,
    quality_score                REAL,
    validation_status            TEXT CHECK(validation_status IN ('pending','passed','failed')),
    validation_failure_reason    TEXT,
    split                        TEXT CHECK(split IN ('train','validation','test') OR split IS NULL),
    created_at                   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_source ON samples(source_id);
CREATE INDEX IF NOT EXISTS idx_samples_split ON samples(split);

-- Cross-model speaker identity groups (see speaker_planning.py). A speaker_key
-- bridges model-scoped voice names (e.g. ElevenLabs "Rachel" vs Kokoro
-- "af_bella") into one identity that can span several models' voice slots.
CREATE TABLE IF NOT EXISTS speaker_identities (
    speaker_key   TEXT PRIMARY KEY,
    gender        TEXT CHECK(gender IN ('female','male','unknown')),
    group_type    TEXT NOT NULL CHECK(group_type IN ('shared','model_specific','held_out')),
    created_at    TEXT NOT NULL
);
-- One row per (speaker_key, source_id) the identity participates in. A
-- 'shared' speaker has one row per model it's used on; 'model_specific' has
-- exactly one row.
CREATE TABLE IF NOT EXISTS speaker_voice_map (
    speaker_key   TEXT NOT NULL REFERENCES speaker_identities(speaker_key),
    source_id     TEXT NOT NULL,
    voice_name    TEXT NOT NULL,
    PRIMARY KEY (speaker_key, source_id)
);
"""

# Columns added after initial POC schema — applied via ALTER on existing DBs.
_TRANSCRIPT_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("utterance_kind", "TEXT NOT NULL DEFAULT 'normal'"),
    ("speech_variant", "TEXT"),
    # Links a 'normal' transcript to its natural-translation equivalents in
    # every other language, so the same underlying line can be compared across
    # languages for one model — see transcript_translate.py. Deliberately
    # nullable with no backfill: every row that exists before this migration
    # keeps concept_id=NULL forever, so this only ever affects newly-generated
    # content, never touches or reinterprets existing transcripts/samples.
    ("concept_id", "TEXT"),
    # Optional target duration bucket for this transcript ('1-2s'/'2-4s'/
    # '4-8s'/'8-15s'/'15-30s'/'30-60s'), set by curriculum content authoring
    # to help steer output length — see transcript_planning.duration_bucket_fill.
    # Nullable, no backfill; a transcript with no target is unconstrained.
    ("target_duration_bucket", "TEXT"),
)

_SAMPLE_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("split_hash", "TEXT"),
    ("split_held_out", "TEXT"),
    # Was going to hold out specific SPEAKER identities (independent of
    # split_held_out, which holds out whole SOURCES/models) via a
    # speaker_split_config.py module — designed and briefly implemented, then
    # deliberately dropped, not needed right now. Column and its speaker_key
    # source data (speaker_identities.group_type) both stay, unused but
    # harmless, so this can be revived later without a new migration.
    ("split_held_out_speaker", "TEXT"),
    # Words-per-minute measured from the actual audio (word_count / duration),
    # computed post-synthesis in worker.py — see speed_planning.py. Nullable,
    # no backfill; only ever populated for newly-generated samples.
    ("measured_wpm", "REAL"),
    # Generalized unseen-split tagging (see held_out_config.py) — same
    # operator-curated train/val/test pattern as split_held_out (whole
    # sources/models), extended to two more independent dimensions: provider
    # and language. A sample can be held out by any combination of the three.
    # Computed at generation time in worker.py (alongside measured_wpm), not
    # just reconstructed later by manifest.py's catch-up pass.
    ("split_held_out_provider", "TEXT"),
    ("split_held_out_language", "TEXT"),
)

_SOURCE_MIGRATIONS: tuple[tuple[str, str], ...] = (
    # `status` only ever said THAT a source was paused, never why — every
    # caller of set_source_status(..., "paused", ...) now also records this,
    # so reactivation decisions don't have to reverse-engineer the cause from
    # job error_reason/logs after the fact.
    ("pause_reason", "TEXT"),
    # Relative importance for hierarchical budget allocation (see
    # allocation_planning.py) — 'flagship'|'low_latency'|'unique_architecture'|
    # 'standard'|'legacy', or NULL. Nullable with no backfill: every source
    # that exists before this migration defaults to NULL, which resolves to
    # a 1.0x multiplier (byte-identical to today's flat per-source quota)
    # until an operator deliberately tags it.
    ("importance_tier", "TEXT"),
    # Explicit multiplier override; wins over importance_tier's derived value
    # when set. NULL means "derive from importance_tier (or 1.0 if that's
    # also NULL)".
    ("importance_multiplier", "REAL"),
    # Architecture-family group (e.g. 'kokoro', 'f5_tts', 'mms_tts') for
    # architecture-aware budget weighting (see allocation_planning.py's
    # resolve_architecture_weight) — without this, a family with many
    # checkpoints (e.g. 15 fine-tunes of one architecture) would silently
    # dominate a family with just 1. NULL = unclassified, treated as neutral
    # (weight 1.0), not excluded. Set at discovery time by
    # model_classification.classify_architecture_family, refined later (if
    # still NULL) from hf_tts_solver's own config.json inspection during
    # resolution.
    ("architecture_family", "TEXT"),
    # ISO date string (HF Hub's createdAt/lastModified) for release-date
    # weighting (see allocation_planning.resolve_release_date_weight) — newer
    # architectures weighted higher for production relevance. NULL = unknown,
    # treated as neutral (weight 1.0), not penalized.
    ("model_release_date", "TEXT"),
)

# Jobs currently has no post-hoc migrations (every existing column is in the
# original CREATE TABLE) — this is the first. Same ALTER-if-missing pattern as
# the three lists above.
_JOB_MIGRATIONS: tuple[tuple[str, str], ...] = (
    # Cross-model speaker identity this job's voice was assigned under (see
    # speaker_planning.py) — 'shared'/'model_specific'/'held_out' group,
    # looked up via speaker_voice_map. Nullable with no backfill: every job
    # created before this migration keeps speaker_key=NULL forever.
    ("speaker_key", "TEXT"),
)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(transcripts)")}
    for col, ddl in _TRANSCRIPT_MIGRATIONS:
        if col not in cols:
            conn.execute(f"ALTER TABLE transcripts ADD COLUMN {col} {ddl}")
    # concept_id only exists on `transcripts` after the ALTER above runs (it's
    # not in the static CREATE TABLE), so this index must be created here —
    # after the column exists — not in SCHEMA's executescript, which runs
    # before this function on every init_db() call and would fail with
    # "no such column" on any database that predates this migration.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_transcripts_concept ON transcripts(concept_id, language_code)"
    )
    sample_cols = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
    for col, ddl in _SAMPLE_MIGRATIONS:
        if col not in sample_cols:
            conn.execute(f"ALTER TABLE samples ADD COLUMN {col} {ddl}")
    source_cols = {row[1] for row in conn.execute("PRAGMA table_info(sources)")}
    for col, ddl in _SOURCE_MIGRATIONS:
        if col not in source_cols:
            conn.execute(f"ALTER TABLE sources ADD COLUMN {col} {ddl}")
    job_cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    for col, ddl in _JOB_MIGRATIONS:
        if col not in job_cols:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {ddl}")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# Han (Chinese/Japanese kanji), Hiragana/Katakana, and Thai — scripts written
# with NO spaces between words at all. `text.split()` on a full sentence in
# one of these silently returns 1 (the whole sentence as "one word"), which
# corrupts anything computed from word_count downstream (see worker.py's
# measured_wpm) without ever raising an error — a real, live bug found via a
# Japanese sample recording word_count=1 for a full customer-service sentence.
_NO_WORD_BOUNDARY_SCRIPT = re.compile(
    r"[一-鿿㐀-䶿豈-﫿"  # Han (CJK unified + ext A + compat)
    r"぀-ゟ゠-ヿ"  # Hiragana, Katakana
    r"฀-๿]"  # Thai
)


def _count_words(text: str) -> int:
    """word_count for the transcripts table — script-aware, not a blind
    text.split(). For scripts with no word-boundary spaces (Han/Kana/Thai,
    see _NO_WORD_BOUNDARY_SCRIPT), counts meaningful (non-space,
    non-punctuation) CHARACTERS instead — the closest available proxy without
    a real word segmenter, and still internally consistent enough for
    measured_wpm to be comparable across clips of the same language, even
    though it isn't literally "words" in the Latin-script sense. Falls back
    to the original space-split behavior for every other script (unchanged
    for the vast majority of languages this pipeline generates)."""
    if not text:
        return 0
    no_space = text.replace(" ", "").replace("　", "")  # incl. CJK full-width space
    if not no_space:
        return 0
    script_chars = len(_NO_WORD_BOUNDARY_SCRIPT.findall(text))
    if script_chars / len(no_space) > 0.3:
        return sum(1 for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in ("P", "C"))
    return len(text.split())


@contextmanager
def get_conn(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    with get_conn(db_path) as conn:
        conn.executescript(SCHEMA)
        _migrate_schema(conn)


# --------------------------------------------------------------------------- sources

def upsert_source(
    *,
    source_id: str,
    source_type: str,
    data_class: str,
    name: str,
    adapter_key: str,
    provider: Optional[str] = None,
    source_url: Optional[str] = None,
    repo_commit: Optional[str] = None,
    license_name: Optional[str] = None,
    commercial_use_ok: bool = False,
    languages: Optional[Sequence[str]] = None,
    speakers_supported: Optional[Sequence[str]] = None,
    voice_cloning: bool = False,
    input_format: Optional[str] = None,
    output_format: Optional[str] = None,
    hardware_req: Optional[str] = None,
    install_notes: Optional[str] = None,
    hosting: Optional[str] = None,
    status: str = "discovered",
    max_retries: int = 2,
    model_release_date: Optional[str] = None,
    db_path: str = DB_PATH,
) -> None:
    now = _now()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sources (source_id, source_type, data_class, name, adapter_key, provider,
                source_url, repo_commit, license_name, commercial_use_ok, languages,
                speakers_supported, voice_cloning, input_format, output_format, hardware_req,
                install_notes, hosting, status, max_retries, model_release_date,
                last_checked_at, created_at, updated_at)
            VALUES (:source_id,:source_type,:data_class,:name,:adapter_key,:provider,:source_url,
                :repo_commit,:license_name,:commercial_use_ok,:languages,:speakers_supported,
                :voice_cloning,:input_format,:output_format,:hardware_req,:install_notes,:hosting,
                :status,:max_retries,:model_release_date,:last_checked_at,:created_at,:updated_at)
            ON CONFLICT(source_id) DO UPDATE SET
                source_type=excluded.source_type, data_class=excluded.data_class, name=excluded.name,
                adapter_key=excluded.adapter_key, provider=excluded.provider, source_url=excluded.source_url,
                repo_commit=excluded.repo_commit, license_name=excluded.license_name,
                commercial_use_ok=excluded.commercial_use_ok, languages=excluded.languages,
                speakers_supported=excluded.speakers_supported, voice_cloning=excluded.voice_cloning,
                input_format=excluded.input_format, output_format=excluded.output_format,
                hardware_req=excluded.hardware_req, install_notes=excluded.install_notes,
                hosting=excluded.hosting, status=excluded.status, max_retries=excluded.max_retries,
                model_release_date=excluded.model_release_date,
                last_checked_at=excluded.last_checked_at, updated_at=excluded.updated_at
            """,
            {
                "source_id": source_id, "source_type": source_type, "data_class": data_class,
                "name": name, "adapter_key": adapter_key, "provider": provider, "source_url": source_url,
                "repo_commit": repo_commit, "license_name": license_name,
                "commercial_use_ok": int(commercial_use_ok),
                "languages": json.dumps(list(languages or [])),
                "speakers_supported": json.dumps(list(speakers_supported or [])),
                "voice_cloning": int(voice_cloning), "input_format": input_format,
                "output_format": output_format, "hardware_req": hardware_req,
                "install_notes": install_notes, "hosting": hosting, "status": status,
                "max_retries": max_retries, "model_release_date": model_release_date,
                "last_checked_at": now,
                "created_at": now, "updated_at": now,
            },
        )


def set_source_status(
    source_id: str, status: str, reason: Optional[str] = None, db_path: str = DB_PATH
) -> None:
    with get_conn(db_path) as conn:
        if reason is not None:
            conn.execute(
                "UPDATE sources SET status=?, pause_reason=?, updated_at=? WHERE source_id=?",
                (status, reason, _now(), source_id),
            )
        else:
            conn.execute(
                "UPDATE sources SET status=?, updated_at=? WHERE source_id=?",
                (status, _now(), source_id),
            )


def set_source_adapter(source_id: str, adapter_key: str, db_path: str = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE sources SET adapter_key=?, updated_at=? WHERE source_id=?",
            (adapter_key, _now(), source_id),
        )


def set_source_importance(
    source_id: str,
    tier: Optional[str] = None,
    multiplier: Optional[float] = None,
    db_path: str = DB_PATH,
) -> None:
    """Tag a source's relative importance for hierarchical_budget() (see
    allocation_planning.py). Both args default to None/clearing — pass only
    `tier` for the common case; `multiplier` is an explicit override for the
    rare case a specific source needs a bespoke weight outside the standard
    tiers."""
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE sources SET importance_tier=?, importance_multiplier=?, updated_at=? WHERE source_id=?",
            (tier, multiplier, _now(), source_id),
        )


def set_source_architecture_family(
    source_id: str, architecture_family: str, db_path: str = DB_PATH, *, only_if_unset: bool = True
) -> None:
    """Tag a source's architecture family (see allocation_planning.py's
    resolve_architecture_weight). Deliberately NOT part of upsert_source's
    INSERT/UPDATE — re-discovery (seed_sources() runs on every orchestrator
    startup) must not silently wipe out a classification made here, the same
    reason importance_tier/importance_multiplier are also excluded from
    upsert_source.

    only_if_unset=True (the default) means this only fills in a currently-NULL
    value — used both by the discovery-time substring classifier (harmless
    here since a brand-new source is always NULL anyway) and by
    hf_tts_solver's resolve-time refinement (which must NOT overwrite a
    discovery-time classifier hit with a possibly-noisier raw config.model_type
    string — it only fills genuine gaps the classifier missed)."""
    with get_conn(db_path) as conn:
        if only_if_unset:
            conn.execute(
                "UPDATE sources SET architecture_family=?, updated_at=? "
                "WHERE source_id=? AND architecture_family IS NULL",
                (architecture_family, _now(), source_id),
            )
        else:
            conn.execute(
                "UPDATE sources SET architecture_family=?, updated_at=? WHERE source_id=?",
                (architecture_family, _now(), source_id),
            )


def get_source(source_id: str, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    with get_conn(db_path) as conn:
        return conn.execute(
            "SELECT * FROM sources WHERE source_id=?", (source_id,)
        ).fetchone()


def list_sources(
    status: Optional[str] = None, data_class: Optional[str] = None, db_path: str = DB_PATH
) -> list[sqlite3.Row]:
    query = "SELECT * FROM sources WHERE 1=1"
    params: list = []
    if status:
        query += " AND status=?"
        params.append(status)
    if data_class:
        query += " AND data_class=?"
        params.append(data_class)
    with get_conn(db_path) as conn:
        return conn.execute(query, params).fetchall()


# ----------------------------------------------------------------------- transcripts

def add_transcript(
    *,
    text: str,
    language: str,
    transcript_id: Optional[str] = None,
    language_code: Optional[str] = None,
    script: Optional[str] = None,
    domain: Optional[str] = None,
    scenario: Optional[str] = None,
    emotion: Optional[str] = None,
    speaking_style: Optional[str] = None,
    gen_model: Optional[str] = None,
    prompt_version: Optional[str] = None,
    utterance_kind: str = "normal",
    speech_variant: Optional[str] = None,
    concept_id: Optional[str] = None,
    target_duration_bucket: Optional[str] = None,
    db_path: str = DB_PATH,
) -> str:
    transcript_id = transcript_id or f"txn_{uuid.uuid4().hex[:16]}"
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO transcripts (transcript_id, text, language, language_code,
                script, domain, scenario, emotion, speaking_style, word_count, char_count,
                gen_model, prompt_version, utterance_kind, speech_variant, concept_id,
                target_duration_bucket, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                transcript_id, text, language, language_code, script, domain, scenario,
                emotion, speaking_style, _count_words(text), len(text), gen_model,
                prompt_version, utterance_kind, speech_variant, concept_id,
                target_duration_bucket, _now(),
            ),
        )
    return transcript_id


def get_transcript(transcript_id: str, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    with get_conn(db_path) as conn:
        return conn.execute(
            "SELECT * FROM transcripts WHERE transcript_id=?", (transcript_id,)
        ).fetchone()


def update_transcript_text(transcript_id: str, text: str, db_path: str = DB_PATH) -> None:
    """Real-corpus samples don't have a transcript until the streamed row is actually
    pulled; the job is created against a placeholder transcript first (to satisfy the
    FK), then this fills in the real text once the adapter returns it."""
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE transcripts SET text=?, word_count=?, char_count=? WHERE transcript_id=?",
            (text, _count_words(text), len(text), transcript_id),
        )


# ------------------------------------------------------------------ speaker identities

def add_speaker_identity(
    speaker_key: str, group_type: str, gender: str = "unknown", db_path: str = DB_PATH
) -> None:
    """See speaker_planning.py. `group_type` is 'shared'/'model_specific'/'held_out' —
    idempotent (INSERT OR IGNORE): calling this again for a speaker_key that already
    exists is a no-op, so a re-run of the one-shot seeding script never overwrites a
    prior assignment."""
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO speaker_identities (speaker_key, gender, group_type, created_at) "
            "VALUES (?,?,?,?)",
            (speaker_key, gender, group_type, _now()),
        )


def add_speaker_voice_mapping(
    speaker_key: str, source_id: str, voice_name: str, db_path: str = DB_PATH
) -> None:
    """Bridges a model-scoped voice name into a cross-model speaker_key. A 'shared'
    speaker gets one row per participating model; 'model_specific' gets exactly one."""
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO speaker_voice_map (speaker_key, source_id, voice_name) "
            "VALUES (?,?,?)",
            (speaker_key, source_id, voice_name),
        )


def get_speaker_for_voice(
    source_id: str, voice_name: str, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """Looks up which speaker_key (if any) a given model's voice was assigned to —
    called from plan_from_transcripts.py right after resolve_voices() picks a voice
    name, so the resulting job can be tagged with the cross-model identity."""
    with get_conn(db_path) as conn:
        return conn.execute(
            """
            SELECT sv.speaker_key, si.group_type, si.gender
            FROM speaker_voice_map sv JOIN speaker_identities si ON si.speaker_key = sv.speaker_key
            WHERE sv.source_id=? AND sv.voice_name=?
            """,
            (source_id, voice_name),
        ).fetchone()


def list_speaker_identities(group_type: Optional[str] = None, db_path: str = DB_PATH) -> list[sqlite3.Row]:
    query = "SELECT * FROM speaker_identities"
    params: list = []
    if group_type:
        query += " WHERE group_type=?"
        params.append(group_type)
    with get_conn(db_path) as conn:
        return conn.execute(query, params).fetchall()


# ----------------------------------------------------------------------- pipeline runs

def start_pipeline_run(triggered_by: Optional[str] = None, db_path: str = DB_PATH) -> str:
    run_id = f"run_{uuid.uuid4().hex[:16]}"
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO pipeline_runs (run_id, started_at, status, triggered_by) VALUES (?,?,?,?)",
            (run_id, _now(), "running", triggered_by),
        )
    return run_id


def end_pipeline_run(run_id: str, status: str = "completed", db_path: str = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE pipeline_runs SET status=?, ended_at=? WHERE run_id=?",
            (status, _now(), run_id),
        )


# ------------------------------------------------------------------------------- jobs

def make_job_id(source_id: str, transcript_id: str, voice_id: Optional[str], config: dict) -> str:
    payload = json.dumps(
        {"source_id": source_id, "transcript_id": transcript_id, "voice_id": voice_id,
         "config": config},
        sort_keys=True,
    )
    return "job_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def create_job(
    source_id: str,
    transcript_id: str,
    voice_id: Optional[str] = None,
    generation_config: Optional[dict] = None,
    pipeline_run_id: Optional[str] = None,
    speaker_key: Optional[str] = None,
    db_path: str = DB_PATH,
) -> str:
    config = generation_config or {}
    job_id = make_job_id(source_id, transcript_id, voice_id, config)
    now = _now()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jobs (job_id, pipeline_run_id, source_id, transcript_id,
                voice_id, generation_config, speaker_key, status, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?, 'pending', ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                pipeline_run_id=CASE
                    WHEN jobs.status IN ('succeeded', 'running', 'claimed') THEN jobs.pipeline_run_id
                    ELSE excluded.pipeline_run_id
                END,
                generation_config=excluded.generation_config,
                status=CASE
                    WHEN jobs.status IN ('succeeded', 'running', 'claimed') THEN jobs.status
                    ELSE 'pending'
                END,
                updated_at=excluded.updated_at
            """,
            (job_id, pipeline_run_id, source_id, transcript_id, voice_id,
             json.dumps(config, sort_keys=True), speaker_key, now, now),
        )
    return job_id


def job_belongs_to_run(job_id: str, pipeline_run_id: str, db_path: str = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT pipeline_run_id FROM jobs WHERE job_id=?",
            (job_id,),
        ).fetchone()
    return bool(row and row["pipeline_run_id"] == pipeline_run_id)


def claim_next_job(
    worker_id: str,
    *,
    pipeline_run_id: Optional[str] = None,
    db_path: str = DB_PATH,
) -> Optional[sqlite3.Row]:
    """Atomically claims one pending job whose source isn't paused/deprecated/failed.

    A single UPDATE ... RETURNING is what makes this safe under concurrent workers:
    SQLite serializes writers, so two workers can never claim the same row.
    """
    now = _now()
    with get_conn(db_path) as conn:
        run_clause = ""
        params: list = [worker_id, now, now]
        if pipeline_run_id:
            run_clause = " AND j.pipeline_run_id = ?"
            params.append(pipeline_run_id)
        row = conn.execute(
            """
            UPDATE jobs SET status='claimed', worker_id=?, updated_at=?
            WHERE job_id = (
                SELECT j.job_id FROM jobs j
                JOIN sources s ON s.source_id = j.source_id
                WHERE j.status = 'pending'
                  AND (j.next_attempt_at IS NULL OR j.next_attempt_at <= ?)
                  AND s.status IN ('approved', 'integrated')
            """
            + run_clause
            + """
                ORDER BY j.created_at
                LIMIT 1
            )
            RETURNING *
            """,
            params,
        ).fetchone()
        return row


def mark_job_running(job_id: str, db_path: str = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE jobs SET status='running', updated_at=? WHERE job_id=?",
            (_now(), job_id),
        )


def mark_job_succeeded(job_id: str, db_path: str = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE jobs SET status='succeeded', updated_at=? WHERE job_id=?",
            (_now(), job_id),
        )


def mark_job_failed(
    job_id: str, error_reason: str, error_class: str = "transient", db_path: str = DB_PATH
) -> str:
    """error_class: 'transient' (timeout/429/connection reset) retries with backoff up to
    the source's max_retries; 'permanent' (auth/invalid-input/content-policy) quarantines
    immediately — never retry a deterministic failure. Also runs the circuit breaker.
    """
    assert error_class in ("transient", "permanent")
    now = _now()
    with get_conn(db_path) as conn:
        job = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if job is None:
            raise KeyError(f"unknown job_id: {job_id}")
        source = conn.execute(
            "SELECT max_retries FROM sources WHERE source_id=?", (job["source_id"],)
        ).fetchone()
        max_retries = source["max_retries"] if source else 2

        retry_count = job["retry_count"] + 1
        # > not >=: max_retries means max_retries RETRIES beyond the first
        # attempt (max_retries+1 total attempts), matching this function's own
        # docstring ("retries ... up to the source's max_retries"). The old
        # >= condition quarantined after only max_retries TOTAL attempts
        # (max_retries-1 real retries) -- for any source configured with
        # max_retries=1 (e.g. bark-oss, vallex-oss, chatterbox-oss in
        # seed_registry.py), that meant zero actual retries: a single
        # transient blip (timeout, connection reset) instantly quarantined
        # the job on its very first failure.
        if error_class == "permanent" or retry_count > max_retries:
            new_status = "quarantined"
            next_attempt_at = None
        else:
            new_status = "pending"
            backoff = min(BACKOFF_BASE_SECONDS * (2 ** (retry_count - 1)), BACKOFF_MAX_SECONDS)
            next_attempt_at = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + backoff)
            )

        conn.execute(
            """
            UPDATE jobs SET status=?, retry_count=?, next_attempt_at=?, error_reason=?,
                error_class=?, updated_at=? WHERE job_id=?
            """,
            (new_status, retry_count, next_attempt_at, error_reason, error_class, now, job_id),
        )

    _check_circuit_breaker(job["source_id"], pipeline_run_id=job["pipeline_run_id"], db_path=db_path)
    return new_status


def cancel_job(job_id: str, db_path: str = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE jobs SET status='cancelled', updated_at=? "
            "WHERE job_id=? AND status IN ('pending','claimed')",
            (_now(), job_id),
        )


def _check_circuit_breaker(
    source_id: str,
    pipeline_run_id: Optional[str] = None,
    window: int = CIRCUIT_BREAKER_WINDOW,
    threshold: float = CIRCUIT_BREAKER_THRESHOLD,
    db_path: str = DB_PATH,
) -> bool:
    """Pauses a source's job intake if its recent failure rate is too high, so a bad
    model/config can't quietly burn the whole run in a retry loop. Returns True if paused.

    Scoped to the current pipeline_run_id when given — pipeline.db accumulates job
    history across every past run (smoke tests, earlier dataset versions, etc.), so
    an all-time query would judge a source by irrelevant old failures and could trip
    on literally its first job in a brand-new run.
    """
    with get_conn(db_path) as conn:
        run_clause = " AND pipeline_run_id = ?" if pipeline_run_id else ""
        params: list = [source_id]
        if pipeline_run_id:
            params.append(pipeline_run_id)
        params.append(window)
        recent = conn.execute(
            f"""
            SELECT status FROM jobs
            WHERE source_id=? AND status IN ('succeeded','quarantined'){run_clause}
            ORDER BY updated_at DESC LIMIT ?
            """,
            params,
        ).fetchall()
        if len(recent) < window:
            return False
        failures = sum(1 for r in recent if r["status"] == "quarantined")
        if failures / len(recent) > threshold:
            reason = (
                f"circuit_breaker: {failures}/{len(recent)} recent jobs quarantined "
                f"(threshold {threshold:.0%})"
            )
            conn.execute(
                "UPDATE sources SET status='paused', pause_reason=?, updated_at=? WHERE source_id=? "
                "AND status NOT IN ('paused','deprecated')",
                (reason, _now(), source_id),
            )
            return True
    return False


def reset_stale_running(stale_after_seconds: int = 900, db_path: str = DB_PATH) -> int:
    """Recovers jobs orphaned by a crashed/killed worker process: `claimed`/`running`
    normally only exist for the duration of one process_one_job() call, so anything
    still in those states after stale_after_seconds didn't fail cleanly — the process
    that held it is gone. Resets to pending so a future worker can pick it back up.
    """
    cutoff = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - stale_after_seconds))
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "UPDATE jobs SET status='pending', worker_id=NULL, updated_at=? "
            "WHERE status IN ('claimed', 'running') AND updated_at < ?",
            (_now(), cutoff),
        )
        return cur.rowcount


def close_idle_pipeline_runs(db_path: str = DB_PATH) -> int:
    """Marks running pipeline_runs completed when they have no in-flight jobs left
    (pending/claimed/running). Succeeded/failed/quarantined/cancelled still count as
    finished work for that run.
    """
    with get_conn(db_path) as conn:
        open_runs = conn.execute(
            "SELECT run_id FROM pipeline_runs WHERE status='running'"
        ).fetchall()
        closed = 0
        for row in open_runs:
            run_id = row["run_id"]
            inflight = conn.execute(
                """
                SELECT COUNT(*) AS n FROM jobs
                WHERE pipeline_run_id=? AND status IN ('pending','claimed','running')
                """,
                (run_id,),
            ).fetchone()["n"]
            if inflight == 0:
                conn.execute(
                    "UPDATE pipeline_runs SET status='completed', ended_at=? WHERE run_id=?",
                    (_now(), run_id),
                )
                closed += 1
        return closed


def requeue_quarantined(source_id: Optional[str] = None, db_path: str = DB_PATH) -> int:
    """Resets quarantined jobs back to pending — for when the root cause (missing key,
    missing package, missing token) has since been fixed. Deliberately explicit and
    manual: quarantine is a terminal state until a human decides otherwise, it never
    auto-retries on its own.
    """
    now = _now()
    with get_conn(db_path) as conn:
        query = ("UPDATE jobs SET status='pending', retry_count=0, next_attempt_at=NULL, "
                 "error_reason=NULL, error_class=NULL, updated_at=? WHERE status='quarantined'")
        params: list = [now]
        if source_id:
            query += " AND source_id=?"
            params.append(source_id)
        cur = conn.execute(query, params)
        return cur.rowcount


def job_status_counts(pipeline_run_id: Optional[str] = None, db_path: str = DB_PATH) -> dict:
    query = "SELECT status, COUNT(*) AS n FROM jobs"
    params: list = []
    if pipeline_run_id:
        query += " WHERE pipeline_run_id=?"
        params.append(pipeline_run_id)
    query += " GROUP BY status"
    with get_conn(db_path) as conn:
        return {r["status"]: r["n"] for r in conn.execute(query, params).fetchall()}


def count_source_active_jobs_in_run(
    source_id: str,
    pipeline_run_id: str,
    db_path: str = DB_PATH,
) -> int:
    """Jobs still pending/claimed/running for one source in a pipeline run."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n FROM jobs
            WHERE pipeline_run_id=? AND source_id=?
              AND status IN ('pending','claimed','running')
            """,
            (pipeline_run_id, source_id),
        ).fetchone()
    return int(row["n"] if row else 0)


def count_source_inflight_jobs_in_run(
    source_id: str,
    pipeline_run_id: str,
    db_path: str = DB_PATH,
) -> int:
    """Jobs a worker has ACTUALLY claimed right now for one source — unlike
    count_source_active_jobs_in_run, excludes 'pending' on purpose. A paused
    source can carry thousands of pending jobs that will never run again (no
    worker will ever claim them), but a 'claimed'/'running' row means some
    worker process, right now, has this source's weights loaded and is mid
    synthesis — deleting its cache out from under it is a real, observed race,
    not a hypothetical one."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n FROM jobs
            WHERE pipeline_run_id=? AND source_id=?
              AND status IN ('claimed','running')
            """,
            (pipeline_run_id, source_id),
        ).fetchone()
    return int(row["n"] if row else 0)


# ---------------------------------------------------------------------------- samples

def upsert_sample(
    *,
    sample_id: str,
    job_id: str,
    source_id: str,
    transcript_id: str,
    data_class: str,
    s3_raw_uri: Optional[str] = None,
    s3_standardized_uri: Optional[str] = None,
    duration: Optional[float] = None,
    sample_rate: Optional[int] = None,
    quality_score: Optional[float] = None,
    validation_status: Optional[str] = None,
    validation_failure_reason: Optional[str] = None,
    split: Optional[str] = None,
    measured_wpm: Optional[float] = None,
    split_held_out: Optional[str] = None,
    split_held_out_provider: Optional[str] = None,
    split_held_out_language: Optional[str] = None,
    db_path: str = DB_PATH,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO samples (sample_id, job_id, source_id, transcript_id, data_class,
                s3_raw_uri, s3_standardized_uri, duration, sample_rate, quality_score,
                validation_status, validation_failure_reason, split, measured_wpm,
                split_held_out, split_held_out_provider, split_held_out_language, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(sample_id) DO UPDATE SET
                s3_raw_uri=excluded.s3_raw_uri, s3_standardized_uri=excluded.s3_standardized_uri,
                duration=excluded.duration, sample_rate=excluded.sample_rate,
                quality_score=excluded.quality_score, validation_status=excluded.validation_status,
                validation_failure_reason=excluded.validation_failure_reason, split=excluded.split,
                measured_wpm=excluded.measured_wpm,
                split_held_out=COALESCE(excluded.split_held_out, samples.split_held_out),
                split_held_out_provider=COALESCE(excluded.split_held_out_provider, samples.split_held_out_provider),
                split_held_out_language=COALESCE(excluded.split_held_out_language, samples.split_held_out_language)
            """,
            (
                sample_id, job_id, source_id, transcript_id, data_class, s3_raw_uri,
                s3_standardized_uri, duration, sample_rate, quality_score, validation_status,
                validation_failure_reason, split, measured_wpm,
                split_held_out, split_held_out_provider, split_held_out_language, _now(),
            ),
        )


def list_samples(
    split: Optional[str] = None,
    *,
    split_field: str = "split",
    dataset_version: Optional[str] = None,
    db_path: str = DB_PATH,
) -> list[sqlite3.Row]:
    allowed = {
        "split", "split_hash", "split_held_out", "split_held_out_speaker",
        "split_held_out_provider", "split_held_out_language",
    }
    field = split_field if split_field in allowed else "split"
    params: list = []
    if dataset_version:
        # Without this, every dataset_version ever generated into the same
        # pipeline.db (legacy runs, smoke tests, earlier versions) gets pooled
        # into whichever manifest is being built right now — the same gap
        # dataset_validate.py had, but here it silently affects the actual
        # shipped train/val/test files, not just a report.
        query = (
            "SELECT sm.* FROM samples sm JOIN jobs j ON j.job_id = sm.job_id "
            "WHERE sm.validation_status='passed' AND ("
            "json_extract(j.generation_config, '$.base_dataset_version') = ? "
            "OR json_extract(j.generation_config, '$.dataset_version') = ?)"
        )
        params.extend([dataset_version, dataset_version])
        if split:
            query += f" AND sm.{field}=?"
            params.append(split)
    else:
        query = "SELECT * FROM samples WHERE validation_status='passed'"
        if split:
            query += f" AND {field}=?"
            params.append(split)
    with get_conn(db_path) as conn:
        return conn.execute(query, params).fetchall()


def assign_sample_split(
    sample_id: str,
    split: str,
    *,
    split_field: str = "split",
    db_path: str = DB_PATH,
) -> None:
    assert split in ("train", "validation", "test")
    allowed = {
        "split", "split_hash", "split_held_out", "split_held_out_speaker",
        "split_held_out_provider", "split_held_out_language",
    }
    field = split_field if split_field in allowed else "split"
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE samples SET {field}=? WHERE sample_id=?", (split, sample_id))
        if field != "split":
            conn.execute("UPDATE samples SET split=? WHERE sample_id=?", (split, sample_id))


def sample_with_joins(sample_id: str, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    with get_conn(db_path) as conn:
        return conn.execute(
            """
            SELECT sm.*, t.text AS transcript_text, t.language, t.domain, t.scenario,
                   t.utterance_kind, t.speech_variant,
                   j.generation_config,
                   s.name AS source_name, s.provider, s.license_name, s.commercial_use_ok
            FROM samples sm
            JOIN transcripts t ON t.transcript_id = sm.transcript_id
            JOIN jobs j ON j.job_id = sm.job_id
            JOIN sources s ON s.source_id = sm.source_id
            WHERE sm.sample_id = ?
            """,
            (sample_id,),
        ).fetchone()


if __name__ == "__main__":
    init_db()
    print(f"initialized registry at {os.path.abspath(DB_PATH)}  (sqlite {sqlite3.sqlite_version})")
