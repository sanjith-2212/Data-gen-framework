"""Build and read the per-(language, register) transcript pools.

A pool is a JSONL file at `work/corpus/<language>/<register>.jsonl`, one
ready-to-speak utterance per line, carrying a running word offset:

    {"i": 41, "w": 512, "n": 12.0, "t": "…", "s": "wikipedia"}

`w` is the cumulative word count *before* this line. That single field is what
makes the plan's non-overlap guarantee real: `plan.py` hands every model a
half-open word range `[word_start, word_end)` per pool, and because the ranges
are disjoint by construction and each line belongs to exactly one range, no two
models can ever be handed the same sentence. Reading a slice is a bisect on `w`,
not a scan.

Building is resumable. If a run dies halfway through a 550,000-word pool, the
next start counts the lines already on disk and continues from there — the
operator's "if crashes should start from where it left" applies to the corpus
just as much as to generation. Text already emitted is remembered by hash so a
restart cannot duplicate it.

Sources are tried in the order `sources.chain_for` gives; if the first is
missing, empty, or produces too little usable text, the next takes over and the
substitution is written into the pool's `sources` field. Nothing is scraped and
nothing is generated.

Global variables:
    POOL_HEADROOM: fraction of extra text to build beyond the planned need.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

from axory.config import settings
from axory.ledger import Ledger
from axory.logging_setup import event, get_logger
from axory.transcripts import sources as src
from axory.transcripts.segment import Utterance, segment_stream

log = get_logger("axory.transcripts.pools")

# Build a little more text than the plan strictly needs. Clips get rejected for
# audio-quality reasons and have to be re-drawn from the same slice; a pool that
# is exactly the planned size would run dry at the very end of a model's run.
POOL_HEADROOM = 0.08

# A source that cannot produce this fraction of what is asked is "thin", and the
# chain moves on to top up from the next one.
_THIN_FRACTION = 0.95

# Streaming reads are the slow part of pool building. Log often enough that a
# stalled dataset is visible in the log within a minute.
_PROGRESS_EVERY_WORDS = 20_000

POOL_OK = "ok"
POOL_THIN = "thin"
POOL_FAILED = "failed"


@dataclass(frozen=True)
class PoolLine:
    """One utterance as stored in a pool file."""

    index: int
    word_offset: int
    words: float
    text: str
    source: str

    @property
    def est_seconds(self) -> float:
        return self.words / (settings.words_per_minute / 60.0)


def pool_path(language: str, register: str) -> Path:
    return settings.corpus_dir / language / f"{register}.jsonl"


def _target_words(language: str, register: str) -> tuple[float, float]:
    """Words-per-utterance target and ceiling, from the clip-length settings."""
    per_second = settings.words_per_minute / 60.0
    return settings.target_clip_sec * per_second, settings.max_clip_sec * per_second


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


@dataclass
class _PoolState:
    """What is already on disk, recovered by replaying the file."""

    lines: int = 0
    words: int = 0
    seen: set[bytes] = None  # type: ignore[assignment]
    used_sources: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.seen is None:
            self.seen = set()
        if self.used_sources is None:
            self.used_sources = []


def _load_state(path: Path) -> _PoolState:
    state = _PoolState()
    if not path.is_file():
        return state
    truncate_at: Optional[int] = None
    with path.open("r", encoding="utf-8") as handle:
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if not raw.endswith("\n"):
                # A crash mid-write leaves a partial final line. Drop it rather
                # than letting a truncated JSON record poison every later read.
                truncate_at = offset
                break
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                truncate_at = offset
                break
            state.lines = int(row["i"]) + 1
            state.words = int(row["w"]) + int(round(float(row["n"])))
            state.seen.add(_digest(row["t"]))
            source = row.get("s", "")
            if source and source not in state.used_sources:
                state.used_sources.append(source)
    if truncate_at is not None:
        log.warning("truncating partial pool line in %s at byte %d", path, truncate_at)
        with path.open("r+", encoding="utf-8") as handle:
            handle.truncate(truncate_at)
    return state


def build_pool(
    language: str,
    register: str,
    words_needed: int,
    *,
    ledger: Optional[Ledger] = None,
    token: str = "",
    headroom: float = POOL_HEADROOM,
) -> _PoolState:
    """Fill one pool to `words_needed` (plus headroom), resuming if partial.

    Returns the final state. The pool is marked `thin` rather than `failed` when
    every source in the chain is exhausted but some text was collected — a model
    can still run against a short pool, it just produces fewer hours, and the
    shortfall is recorded instead of being discovered as a mystery later.
    """
    goal = int(words_needed * (1.0 + headroom))
    path = pool_path(language, register)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = _load_state(path)
    if state.words >= goal:
        log.info(
            "pool %s/%s already complete: %d words in %d lines",
            language, register, state.words, state.lines,
        )
        _record(ledger, language, register, path, state, POOL_OK)
        return state

    log.info(
        "building pool %s/%s: have %d words, need %d (+%d%% headroom -> %d)",
        language, register, state.words, words_needed, int(headroom * 100), goal,
    )
    target_words, max_words = _target_words(language, register)
    chain = src.chain_for(language, register)
    if not chain:
        _record(ledger, language, register, path, state, POOL_FAILED,
                reason="no source in chain supports this language")
        return state

    failures: list[str] = []
    with path.open("a", encoding="utf-8") as handle:
        for source in chain:
            if state.words >= goal:
                break
            before = state.words
            try:
                _drain(source, language, state, handle, goal, target_words, max_words, token)
            except Exception as exc:
                # A dead dataset is expected often enough (gated repos, removed
                # scripts, HTTP 400 on the parquet branch) that it must degrade
                # to the next source rather than kill the build.
                reason = f"{source.describe()}: {type(exc).__name__}: {exc}"
                log.warning("source failed for %s/%s -- %s", language, register, reason)
                failures.append(reason)
                continue
            gained = state.words - before
            if gained:
                if source.label not in state.used_sources:
                    state.used_sources.append(source.label)
                log.info(
                    "  %s contributed %d words to %s/%s (total %d/%d)",
                    source.label, gained, language, register, state.words, goal,
                )
            if state.words < goal and gained < (goal - before) * _THIN_FRACTION:
                log.info(
                    "  %s is thin for %s/%s (%d of %d words) -- rebalancing to next source",
                    source.label, language, register, gained, goal - before,
                )

    status = POOL_OK if state.words >= words_needed else (
        POOL_THIN if state.words > 0 else POOL_FAILED
    )
    reason = "" if status == POOL_OK else (
        f"got {state.words} of {words_needed} words; " + "; ".join(failures[:3])
    )
    _record(ledger, language, register, path, state, status, reason=reason)
    event(
        "pool.built", language=language, register=register, status=status,
        words=state.words, lines=state.lines, needed=words_needed,
        sources=",".join(state.used_sources),
    )
    if status != POOL_OK:
        log.warning("pool %s/%s finished %s: %s", language, register, status, reason)
    return state


def _drain(
    source: src.CorpusSource,
    language: str,
    state: _PoolState,
    handle,
    goal: int,
    target_words: float,
    max_words: float,
    token: str,
) -> None:
    """Pull from one source until the pool hits `goal` or the source ends."""
    log.debug("streaming %s for %s", source.describe(), language)
    last_logged = state.words
    started = time.time()
    for label, utterance in _utterances(source, language, target_words, max_words, token):
        digest = _digest(utterance.text)
        if digest in state.seen:
            continue
        state.seen.add(digest)
        record = {
            "i": state.lines,
            "w": state.words,
            "n": round(utterance.words, 2),
            "t": utterance.text,
            "s": label,
        }
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        state.lines += 1
        state.words += int(round(utterance.words))
        if state.words - last_logged >= _PROGRESS_EVERY_WORDS:
            rate = (state.words - last_logged) / max(1e-6, time.time() - started)
            log.debug(
                "  %s/%s %d/%d words (%.0f w/s) via %s",
                language, source.label, state.words, goal, rate, source.describe(),
            )
            last_logged = state.words
            started = time.time()
            handle.flush()
        if state.words >= goal:
            break
    handle.flush()
    os.fsync(handle.fileno())


def _utterances(
    source: src.CorpusSource,
    language: str,
    target_words: float,
    max_words: float,
    token: str,
) -> Iterator[tuple[str, Utterance]]:
    """(source label, utterance) pairs; a `mix` source interleaves its parts.

    Interleaving is deterministic credit-based round robin: every part earns
    its weight each turn and the richest part emits the next utterance, so the
    pool's composition tracks the weights line by line rather than only on
    average — which matters because consecutive lines go to the same model.
    A part that ends or fails drops out and the rest share its weight.
    """
    if source.kind != "mix":
        documents = src.iter_texts(source, token=token)
        min_words = float(source.option("min_words") or 0)
        for utterance in segment_stream(
            documents, language, target_words=target_words, max_words=max_words
        ):
            if utterance.words >= min_words:
                yield source.label, utterance
        return

    streams = {
        part.label: _utterances(part, language, target_words, max_words, token)
        for part in source.parts
    }
    weights = {part.label: w for part, w in zip(source.parts, source.weights)}
    credit = {label: 0.0 for label in streams}
    while streams:
        total = sum(weights[label] for label in streams)
        for label in streams:
            credit[label] += weights[label] / total
        label = max(streams, key=lambda name: credit[name])
        credit[label] -= 1.0
        try:
            yield next(streams[label])
        except StopIteration:
            log.info("  mix %s: part %s exhausted", source.label, label)
            del streams[label]
        except Exception as exc:
            log.warning("  mix %s: part %s failed (%s: %s); continuing without it",
                        source.label, label, type(exc).__name__, exc)
            del streams[label]


def _record(
    ledger: Optional[Ledger],
    language: str,
    register: str,
    path: Path,
    state: _PoolState,
    status: str,
    reason: str = "",
) -> None:
    if ledger is None:
        return
    ledger.upsert_pool(
        language, register, path=str(path), total_words=state.words,
        total_lines=state.lines, sources=",".join(state.used_sources),
        status=status, reason=reason,
    )


def build_all(
    requirements: dict[tuple[str, str], int],
    *,
    ledger: Optional[Ledger] = None,
    token: str = "",
) -> dict[tuple[str, str], str]:
    """Build every pool the plan needs, largest first.

    Largest-first because the big pools are the ones that fail slowly; finding
    out on pool 3 of 200 that a 550,000-word Marathi pool cannot be filled is
    far better than finding out after five hours of small ones succeeded.
    """
    ordered = sorted(requirements.items(), key=lambda kv: -kv[1])
    statuses: dict[tuple[str, str], str] = {}
    for position, ((language, register), words) in enumerate(ordered, start=1):
        log.info(
            "[pool %d/%d] %s/%s needs %d words",
            position, len(ordered), language, register, words,
        )
        try:
            build_pool(language, register, words, ledger=ledger, token=token)
        except Exception as exc:
            log.exception("pool %s/%s build crashed", language, register)
            statuses[(language, register)] = POOL_FAILED
            if ledger is not None:
                ledger.record_skip(
                    "pool", f"{language}/{register}", f"{type(exc).__name__}: {exc}"
                )
            continue
        row = ledger.pool(language, register) if ledger else None
        statuses[(language, register)] = row["status"] if row else POOL_OK
    return statuses


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class PoolReader:
    """Random access into one pool file by word offset.

    The index (one int per line) is held in memory; at ~13 words per line the
    largest pool is around 42,000 lines, so the whole index for all 200 pools is
    a few megabytes. The text itself stays on disk and is read by seek.
    """

    def __init__(self, language: str, register: str) -> None:
        self.language = language
        self.register = register
        self.path = pool_path(language, register)
        self._offsets: list[int] = []   # cumulative words before each line
        self._byte_at: list[int] = []   # byte position of each line
        self._total_words = 0
        self._load_index()

    def _load_index(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"pool not built: {self.path}")
        with self.path.open("rb") as handle:
            while True:
                position = handle.tell()
                raw = handle.readline()
                if not raw or not raw.endswith(b"\n"):
                    break
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    break
                self._byte_at.append(position)
                self._offsets.append(int(row["w"]))
                self._total_words = int(row["w"]) + int(round(float(row["n"])))
        log.debug(
            "indexed pool %s/%s: %d lines, %d words",
            self.language, self.register, len(self._offsets), self._total_words,
        )

    def __len__(self) -> int:
        return len(self._offsets)

    @property
    def total_words(self) -> int:
        return self._total_words

    def _line(self, index: int) -> PoolLine:
        with self.path.open("r", encoding="utf-8") as handle:
            handle.seek(self._byte_at[index])
            row = json.loads(handle.readline())
        return PoolLine(
            index=int(row["i"]), word_offset=int(row["w"]),
            words=float(row["n"]), text=row["t"], source=row.get("s", ""),
        )

    def slice_lines(self, word_start: int, word_end: int) -> Iterator[PoolLine]:
        """Yield every line whose word offset falls in `[word_start, word_end)`.

        Half-open on both ends, matching the plan's ranges exactly — a line at
        offset `word_end` belongs to the *next* model, not this one.
        """
        if not self._offsets:
            return
        first = bisect_right(self._offsets, word_start) - 1
        if first < 0:
            first = 0
        # `word_start` may land mid-line if a previous pool build packed
        # differently; skip forward to the first line fully inside the range.
        while first < len(self._offsets) and self._offsets[first] < word_start:
            first += 1
        with self.path.open("r", encoding="utf-8") as handle:
            handle.seek(self._byte_at[first] if first < len(self._byte_at) else 0)
            for index in range(first, len(self._offsets)):
                if self._offsets[index] >= word_end:
                    return
                raw = handle.readline()
                if not raw:
                    return
                row = json.loads(raw)
                yield PoolLine(
                    index=int(row["i"]), word_offset=int(row["w"]),
                    words=float(row["n"]), text=row["t"], source=row.get("s", ""),
                )

    def available_words(self, word_start: int, word_end: int) -> int:
        """How much of a requested range this pool can actually serve."""
        return max(0, min(word_end, self._total_words) - word_start)


def open_readers(pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], PoolReader]:
    readers: dict[tuple[str, str], PoolReader] = {}
    for language, register in pairs:
        try:
            readers[(language, register)] = PoolReader(language, register)
        except FileNotFoundError as exc:
            log.warning("%s", exc)
    return readers
