"""A local pool of real reference speakers, built from the Azure speech corpora.

`refspeakers` was written around the MLAAD bucket, which has a few hundred
candidate clips per language and almost none with transcripts for Hindi. A
Hindi-only run asks far more of its references: ~20 cloning models, 30-70 hours
each, all in one language. Rotating each model through eight voices would make
the speaker distribution the weakest part of the dataset, so this builds a pool
of thousands of genuine Hindi speakers, each clip with its transcript, from the
corpora already in the operator's container under `real/hindi_raw/`:

    indicvoices   ~500 speakers per shard, 4 states, read / extempore /
                  conversational speech, male and female
    lahaja        speakers whose first language is not Hindi (accent variety)
    fleurs        read Wikipedia sentences, studio-ish quality

Every candidate segment must be 3-14 s, carry a transcript, and pass a crude
quality gate (estimated SNR and clipping) — a cloning model copies the channel
as faithfully as the voice, so a noisy reference becomes a noisy clip. At most
`per_speaker` clips are kept per speaker, so the pool is wide rather than deep.

The pool lives at `<refspk_dir>/<lang>/pool/` with an `index.json`. When it
exists, `refspeakers.fetch` draws from it (seeded per model, distinct speakers
first) instead of listing the reference bucket.
"""
from __future__ import annotations

import io
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from axory.config import settings
from axory.logging_setup import get_logger

log = get_logger("axory.refpool")

MIN_SEC = 3.0
MAX_SEC = 14.0
MIN_SNR_DB = 18.0


@dataclass
class PoolEntry:
    file: str          # relative to the pool directory
    speaker: str
    gender: str
    source: str
    region: str
    duration: float
    snr_db: float
    transcript: str


def pool_dir(language: str) -> Path:
    return settings.refspk_dir / language / "pool"


def index_path(language: str) -> Path:
    return pool_dir(language) / "index.json"


def load_index(language: str) -> list[PoolEntry]:
    path = index_path(language)
    if not path.is_file():
        return []
    return [PoolEntry(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


def _quality(samples: np.ndarray, rate: int) -> tuple[float, float]:
    """(estimated SNR in dB, fraction of clipped samples)."""
    frame = max(1, int(rate * 0.02))
    usable = len(samples) - len(samples) % frame
    if usable < frame * 10:
        return 0.0, 1.0
    energy = (samples[:usable].reshape(-1, frame).astype("float64") ** 2).mean(axis=1) + 1e-12
    noise = np.percentile(energy, 10)
    speech = np.percentile(energy, 90)
    clipped = float(np.mean(np.abs(samples) > 0.995))
    return 10.0 * np.log10(speech / noise), clipped


def _trim(samples: np.ndarray, rate: int) -> np.ndarray:
    from axory.refspeakers import _speech_bounds

    start, end = _speech_bounds(samples, rate)
    return samples[start:end]


def _candidates_parquet(prefix: str, source: str, *, audio_col: str, speaker_col: str,
                        shards: int, region_col: str = "", scenarios=()) -> Iterator[dict]:
    import fsspec
    import pyarrow.parquet as pq
    import soundfile as sf

    from axory.transcripts.hindi_sources import _blob_url, _list, clean_annotation

    fs = fsspec.filesystem("http", block_size=4 * 2**20)
    keys = _list(prefix, ".parquet")[:shards]
    for key in keys:
        log.info("refpool: reading %s", key)
        try:
            with fs.open(_blob_url(key), "rb") as handle:
                pf = pq.ParquetFile(handle)
                cols = [c for c in (audio_col, speaker_col, "text", "gender", "duration",
                                    "scenario", region_col) if c and c in pf.schema_arrow.names]
                for rg in range(pf.num_row_groups):
                    for row in pf.read_row_group(rg, columns=cols).to_pylist():
                        if scenarios and row.get("scenario") not in scenarios:
                            continue
                        duration = float(row.get("duration") or 0)
                        if duration and not (MIN_SEC <= duration <= MAX_SEC + 2):
                            continue
                        text = clean_annotation(row.get("text") or "")
                        if len(text.split()) < 4:
                            continue
                        audio = row[audio_col]
                        try:
                            samples, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
                        except Exception:
                            continue
                        yield dict(samples=samples, rate=rate, text=text, source=source,
                                   speaker=f"{source}:{row.get(speaker_col)}",
                                   gender=str(row.get("gender") or "").lower(),
                                   region=str(row.get(region_col) or ""))
        except Exception as exc:
            log.warning("refpool: %s failed: %s", key, exc)


def _candidates_fleurs() -> Iterator[dict]:
    import soundfile as sf
    import tarfile

    from axory.transcripts.hindi_sources import _cached

    base = "real/hindi_raw/fleurs_hi_in/data/hi_in/"
    for split in ("dev", "test", "train"):
        rows = {}
        for raw in _cached(f"{base}{split}.tsv").read_text(encoding="utf-8").splitlines():
            cols = raw.split("\t")
            if len(cols) > 6:
                rows[cols[1]] = cols
        with tarfile.open(_cached(f"{base}audio/{split}.tar.gz")) as tar:
            for member in tar:
                name = Path(member.name).name
                cols = rows.get(name)
                if not cols or not member.isfile():
                    continue
                samples, rate = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32")
                # FLEURS has no speaker id; the sentence id is per recording
                # session, which is the closest proxy and keeps duplicates down.
                yield dict(samples=samples, rate=rate, text=cols[2], source="fleurs",
                           speaker=f"fleurs:{cols[0]}:{cols[6]}", gender=cols[6].lower(),
                           region="")


def build(language: str = "hi", *, target: int = 2000, per_speaker: int = 2,
          indicvoices_shards: int = 8, lahaja_shards: int = 4) -> list[PoolEntry]:
    """Fill the pool up to `target` clips. Resumable: existing entries are kept."""
    import soundfile as sf

    if language != "hi":
        raise ValueError("the local reference pool is only defined for Hindi")
    directory = pool_dir(language)
    directory.mkdir(parents=True, exist_ok=True)
    entries = load_index(language)
    per = {}
    for entry in entries:
        per[entry.speaker] = per.get(entry.speaker, 0) + 1
    log.info("refpool: %d clips from %d speakers already in the pool", len(entries), len(per))

    streams = [
        _candidates_parquet("real/hindi_raw/lahaja/data/", "lahaja", audio_col="audio_filepath",
                            speaker_col="sp_id", shards=lahaja_shards,
                            region_col="native_state"),
        _candidates_fleurs(),
        _candidates_parquet("real/hindi_raw/indicvoices_hindi/hindi/", "indicvoices",
                            audio_col="audio_filepath", speaker_col="speaker_id",
                            shards=indicvoices_shards, region_col="district"),
    ]
    # Lahaja and FLEURS are small and capped by speaker count; IndicVoices
    # supplies the bulk. Round-robin so a crash midway still leaves a mix.
    rejected = {"snr": 0, "clip": 0, "dur": 0, "speaker": 0}
    saved_since_flush = 0
    active = list(streams)
    while active and len(entries) < target:
        for stream in list(active):
            try:
                cand = next(stream)
            except StopIteration:
                active.remove(stream)
                continue
            if per.get(cand["speaker"], 0) >= per_speaker:
                rejected["speaker"] += 1
                continue
            samples = cand["samples"]
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            samples = _trim(samples, cand["rate"])
            duration = len(samples) / cand["rate"]
            if not MIN_SEC <= duration <= MAX_SEC:
                rejected["dur"] += 1
                continue
            snr, clipped = _quality(samples, cand["rate"])
            if clipped > 0.001:
                rejected["clip"] += 1
                continue
            if snr < MIN_SNR_DB:
                rejected["snr"] += 1
                continue
            n = per.get(cand["speaker"], 0)
            safe = "".join(ch if ch.isalnum() else "_" for ch in cand["speaker"])[:60]
            name = f"{safe}__{n}.wav"
            sf.write(str(directory / name), samples, cand["rate"])
            (directory / name).with_suffix(".txt").write_text(cand["text"], encoding="utf-8")
            entries.append(PoolEntry(
                file=name, speaker=cand["speaker"], gender=cand["gender"],
                source=cand["source"], region=cand["region"], duration=round(duration, 2),
                snr_db=round(snr, 1), transcript=cand["text"],
            ))
            per[cand["speaker"]] = n + 1
            saved_since_flush += 1
            if saved_since_flush >= 100:
                _save(language, entries)
                saved_since_flush = 0
                log.info("refpool: %d clips, %d speakers (rejected %s)",
                         len(entries), len(per), rejected)
            if len(entries) >= target:
                break
    _save(language, entries)
    log.info("refpool: done — %d clips, %d speakers (rejected %s)", len(entries), len(per), rejected)
    return entries


def _save(language: str, entries: list[PoolEntry]) -> None:
    path = index_path(language)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([asdict(e) for e in entries], ensure_ascii=False, indent=0),
                   encoding="utf-8")
    tmp.replace(path)


def sample(language: str, count: int, seed: str) -> list[PoolEntry]:
    """`count` entries, distinct speakers first, deterministic for `seed`.

    Gender-balanced where the pool knows the gender, so a model's voices are not
    skewed by whichever corpus happened to be read first.
    """
    entries = load_index(language)
    if not entries:
        return []
    rng = random.Random(seed)
    by_speaker: dict[str, list[PoolEntry]] = {}
    for entry in entries:
        by_speaker.setdefault(entry.speaker, []).append(entry)
    speakers = list(by_speaker)
    rng.shuffle(speakers)
    groups = {"female": [], "male": [], "": []}
    for speaker in speakers:
        g = by_speaker[speaker][0].gender
        groups["female" if g.startswith("f") else "male" if g.startswith("m") else ""].append(speaker)
    order: list[str] = []
    while any(groups.values()):
        for key in ("female", "male", ""):
            if groups[key]:
                order.append(groups[key].pop())
    chosen = [rng.choice(by_speaker[s]) for s in order[:count]]
    if len(chosen) < count:
        rest = [e for e in entries if e not in chosen]
        rng.shuffle(rest)
        chosen += rest[: count - len(chosen)]
    return chosen
