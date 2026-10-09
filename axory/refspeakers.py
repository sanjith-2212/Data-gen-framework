"""Reference audio for the voice-cloning models, drawn from the MLAAD bucket.

Most of the 84 models clone a voice from a short prompt clip rather than
offering built-in speakers, so each (model, language) pair needs same-language
reference audio. The operator's instruction: "randomly take reference speakers
(reference audios) from the mlaad/fake data or real/ data or pretrain-real/
wherever you find that language", and where no same-language reference exists,
"skip that language for that model" and report it.

Preference order is `real` → `pretrain-real` → `fake`, which is not the order
the operator listed but is the order that produces better output: `real` is
genuine human speech, while `fake` is another generator's output, and cloning a
synthetic voice compounds one model's artifacts into another's. `fake` is still
used when it is the only source for a language — several Indic languages exist
nowhere else in the bucket.

Four of our forty languages have no reference audio anywhere in the bucket
(`gu`, `my`, `no`, `pa`), so cloning models simply skip them; preset-voice and
single-voice models are unaffected because they never call in here.

REFERENCE TRANSCRIPTS. A whole class of cloning model — Dia, F5-TTS, MOSS-TTSD,
MARS5, CosyVoice's zero-shot path — cannot use a prompt clip on audio alone. They
are trained to *continue* a prompt, so without being told what the prompt says
they cannot tell which part of what they hear has already been spoken, and the
output truncates: Dia returned 0.86, 1.54 and 2.90 seconds for a 19-word sentence
that takes 5-6 seconds unprompted. Every one of those is a rejected clip.

The bucket does carry the transcripts, in a place that is easy to miss. Each
`real/<lang>/` and `pretrain-real/<lang>/` directory has a `meta.csv` — comma
delimited, unlike the pipe-delimited one under `fake/` — with a `transcript`
column. It is empty for the LibriSpeech rows that make up `real/en`, but the
VoxPopuli and FLEURS rows under `pretrain-real/` are fully transcribed: 226,418
clips across 31 of the 40 languages once the 3-15 s duration window is applied.

SILENCE. Every clip is trimmed before it is handed to a model, because the
padding on a Common Voice recording is not cosmetic — it is part of the example
the model is shown. A cloning model is conditioned on (prompt text, prompt
audio) and asked to continue in the same manner, so a reference that spends 2.9
of its 7.8 seconds saying nothing teaches it that this speaker pauses for
seconds at a time. Step-Audio-TTS-3B, given exactly that clip, read a 17-word
sentence in 24.4 s of which 12.5 s was one unbroken silence, then began saying
the word "Assistant" over and over; 17 of 30 sentences overran. The upstream
demo reference for the same model has 0.21 s of padding in total. Trimming ours
to match costs nothing and is the difference between a usable model and a
rejected one.

`fetch(require_transcript=True)` restricts a language to those clips, and every
downloaded clip's transcript is written to a `.txt` sidecar beside the audio.
The sidecar rather than a new field on the request is deliberate: recipes run
behind a `synthesize(runtime, text, out_wav, *, voice_id, language)` signature
that dozens of files already implement, several of them in their own
subprocesses, and widening it would break all of them at once. A recipe that
wants the prompt text reads `reference_transcript(voice_id)`; one that does not
never knows the file is there.

Global variables:
    LANGUAGE_ALIASES: our language code -> the directory names MLAAD uses.
    REF_MIN_SEC / REF_MAX_SEC: usable duration window for a reference clip.
    REF_MIN_SPEECH_SEC: shortest acceptable clip once silence is trimmed off.
    TRANSCRIPT_SUFFIX: extension of the sidecar written beside a clip.
"""
from __future__ import annotations

import csv
import io
import json
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from axory import s3io
from axory.config import settings
from axory.logging_setup import event, get_logger

log = get_logger("axory.refspeakers")

# MLAAD writes Chinese as `zh-cn`; a few languages appear under both names.
LANGUAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "zh": ("zh", "zh-cn"),
    "no": ("no", "nb", "nn"),
    "he": ("he", "iw"),
}

# Most cloning models want 3-15 s of clean speech. Shorter gives the encoder too
# little to work with; much longer wastes VRAM and, for some models, is truncated
# anyway.
REF_MIN_SEC = 3.0
REF_MAX_SEC = 15.0

# After trimming. Lower than REF_MIN_SEC on purpose: a 4 s Common Voice clip is
# routinely 2.5 s of speech between two pads, and 2.5 s of speech is a better
# reference than 4 s of speech-and-silence. Below this there is genuinely too
# little voice for a speaker encoder, and the clip is dropped.
REF_MIN_SPEECH_SEC = 2.0

# Silence detection. A frame is speech when its energy is within this many dB of
# the loudest frame; 35 dB is the usual choice and is forgiving enough to keep
# breaths and quiet sentence-final syllables.
_TRIM_TOP_DB = 35.0
_TRIM_FRAME_SEC = 0.020
# Left in place at each end. Cutting exactly at the threshold clips the attack
# of the first phoneme, which is audible; 60 ms is inaudible and safe.
_TRIM_PAD_SEC = 0.060
# Do not rewrite the file for less than this — a rewrite costs a read, an encode
# and a rename, and 100 ms of padding harms nothing.
_TRIM_MIN_GAIN_SEC = 0.100
# soundfile writes these reliably. Anything else (mp3, m4a) is left alone rather
# than re-encoded through a codec this process may not have.
_TRIMMABLE_SUFFIXES = (".wav", ".flac", ".ogg")

# How many candidate keys to list per (language, tier). Listing every object in
# `fake/en/` would be tens of thousands of keys for no benefit — a few hundred
# candidates already gives more speaker variety than any single model will use.
_CANDIDATES_PER_TIER = 400
_AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")

INDEX_PATH = settings.refspk_dir / "index.json"
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: Optional[dict] = None

# Written beside a downloaded clip when its transcript is known.
TRANSCRIPT_SUFFIX = ".txt"

# `<tier>/<dir>/meta.csv`, cached per (language, tier) as key-name -> transcript.
TRANSCRIPT_INDEX_PATH = settings.refspk_dir / "transcripts.json"
_TRANSCRIPT_LOCK = threading.Lock()
_TRANSCRIPT_CACHE: Optional[dict] = None

# Only these tiers are worth reading a manifest for. `fake/` has a `transcript`
# column and it is empty in every row sampled — the generators' own prompts were
# not kept — so the GETs would buy nothing.
_TRANSCRIBED_TIERS = ("real", "pretrain-real")


@dataclass(frozen=True)
class ReferenceClip:
    """One downloaded reference recording."""

    language: str
    tier: str          # real | pretrain-real | fake
    key: str
    path: Path
    speaker: str       # a stable, human-readable speaker/voice identifier
    transcript: str = ""   # what is said in the clip, "" when unknown

    @property
    def is_synthetic(self) -> bool:
        return self.tier == "fake"

    @property
    def transcript_path(self) -> Path:
        return self.path.with_suffix(TRANSCRIPT_SUFFIX)


def reference_transcript(voice_id) -> str:
    """The transcript sidecar for a reference clip path, or "" if there is none.

    The one function a recipe needs from this module, and written so it can be
    copied into one verbatim: it takes the `voice_id` string a recipe is handed,
    tolerates every not-a-path value the protocol uses ("default", "", None),
    and never raises. Recipes run in isolated virtualenvs that do not have
    `axory` importable, which is why it must stay this self-contained.
    """
    try:
        candidate = str(voice_id or "").strip()
        if not candidate:
            return ""
        sidecar = Path(candidate).with_suffix(TRANSCRIPT_SUFFIX)
        if not sidecar.is_file():
            return ""
        return sidecar.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _dir_names(language: str) -> tuple[str, ...]:
    return LANGUAGE_ALIASES.get(language, (language,))


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


def build_index(languages: Sequence[str], *, refresh: bool = False) -> dict:
    """List candidate reference keys per language and cache the result.

    Cached to disk because listing is the slow part (many thousands of S3
    LIST calls across 40 languages and three tiers) and the reference bucket is
    static — a crashed run should not pay for it twice.
    """
    global _INDEX_CACHE
    with _INDEX_LOCK:
        if not refresh and INDEX_PATH.is_file():
            index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            missing = [lang for lang in languages if lang not in index]
            if not missing:
                _INDEX_CACHE = index
                return index
            log.info("reference index missing %d languages; extending", len(missing))
        else:
            index = {}

        for language in languages:
            if language in index and not refresh:
                continue
            entry: dict[str, list[str]] = {}
            for tier in settings.ref_prefixes:
                keys: list[str] = []
                for name in _dir_names(language):
                    prefix = f"{tier}/{name}/"
                    try:
                        found = list(s3io.list_keys(
                            settings.ref_bucket, prefix,
                            limit=_CANDIDATES_PER_TIER, suffixes=_AUDIO_SUFFIXES,
                        ))
                    except Exception as exc:
                        log.warning("listing s3://%s/%s failed: %s",
                                    settings.ref_bucket, prefix, exc)
                        continue
                    keys.extend(found)
                if keys:
                    entry[tier] = keys
                    log.debug("reference %s/%s: %d candidates", tier, language, len(keys))
            index[language] = entry
            total = sum(len(v) for v in entry.values())
            if total:
                log.info(
                    "reference index %s: %d clips across %s",
                    language, total, ",".join(entry) or "-",
                )
            else:
                log.warning("reference index %s: NO reference audio in any tier", language)

        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = INDEX_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        tmp.replace(INDEX_PATH)
        _INDEX_CACHE = index
        return index


def _index(languages: Sequence[str] = ()) -> dict:
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        if INDEX_PATH.is_file():
            _INDEX_CACHE = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        else:
            _INDEX_CACHE = build_index(languages)
    return _INDEX_CACHE


# ---------------------------------------------------------------------------
# Transcripts
# ---------------------------------------------------------------------------


def _load_manifest(tier: str, directory: str) -> dict[str, str]:
    """`<tier>/<directory>/meta.csv` as filename -> transcript, empties dropped.

    The three manifests in this bucket do not agree on a schema and there is no
    version marker to tell them apart, so the format is sniffed rather than
    assumed: `real/` and `pretrain-real/` are comma-delimited (11 and 12 columns
    — `pretrain-real` inserts `sample_rate`), `fake/` is pipe-delimited with 10.
    `csv.Sniffer` handles all three, and a header-driven `DictReader` means a
    column moving does not silently shift the data one across.
    """
    key = f"{tier}/{directory}/meta.csv"
    try:
        raw = s3io.get_bytes(settings.ref_bucket, key).decode("utf-8", "replace")
    except Exception as exc:
        log.debug("no manifest at s3://%s/%s (%s)", settings.ref_bucket, key, exc)
        return {}

    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",|\t;")
    except csv.Error:
        dialect = csv.excel

    out: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(raw), dialect=dialect):
        transcript = (row.get("transcript") or "").strip()
        path = (row.get("path") or "").strip()
        if not transcript or not path:
            continue
        # `real/` writes a bare filename, `fake/` a `./fake/<lang>/<model>/name`
        # path. Only the last component is stable across the two.
        out[Path(path).name] = transcript
    return out


def _transcripts(language: str) -> dict[str, dict[str, str]]:
    """Cached tier -> {filename: transcript} for one language.

    Cached on disk for the same reason the key index is: these are up to eight
    thousand rows per language per tier, and re-reading forty of them on every
    worker start would be a few hundred megabytes of S3 traffic to learn
    something that cannot change.
    """
    global _TRANSCRIPT_CACHE
    with _TRANSCRIPT_LOCK:
        if _TRANSCRIPT_CACHE is None:
            try:
                _TRANSCRIPT_CACHE = json.loads(
                    TRANSCRIPT_INDEX_PATH.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                _TRANSCRIPT_CACHE = {}
        if language in _TRANSCRIPT_CACHE:
            return _TRANSCRIPT_CACHE[language]

        entry: dict[str, dict[str, str]] = {}
        for tier in _TRANSCRIBED_TIERS:
            merged: dict[str, str] = {}
            for directory in _dir_names(language):
                merged.update(_load_manifest(tier, directory))
            if merged:
                entry[tier] = merged
        _TRANSCRIPT_CACHE[language] = entry

        TRANSCRIPT_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = TRANSCRIPT_INDEX_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_TRANSCRIPT_CACHE, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(TRANSCRIPT_INDEX_PATH)
        log.info("reference transcripts %s: %s", language,
                 ", ".join(f"{t}={len(v)}" for t, v in entry.items()) or "none")
        return entry


def transcript_for(language: str, tier: str, key: str) -> str:
    return (_transcripts(language).get(tier) or {}).get(Path(key).name, "")


def _has_local(language: str) -> bool:
    from axory import refpool

    return refpool.index_path(language).is_file()


def has_transcribed_reference(language: str) -> bool:
    """Whether any clip in this language comes with its transcript.

    Consulted before a model that *requires* prompt text is given the language
    at all, so the pair is skipped up front rather than producing a run of
    truncated clips that the duration filter then rejects one at a time.
    """
    if _has_local(language):
        return True
    entry = _index().get(language) or {}
    for tier in _TRANSCRIBED_TIERS:
        known = (_transcripts(language).get(tier) or {})
        if not known:
            continue
        if any(Path(key).name in known for key in entry.get(tier) or ()):
            return True
    return False


def available_languages() -> set[str]:
    return {lang for lang, tiers in _index().items() if any(tiers.values())}


def has_reference(language: str) -> bool:
    if _has_local(language):
        return True
    entry = _index().get(language) or {}
    return any(entry.values())


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def _speaker_name(tier: str, key: str) -> str:
    """A readable speaker id for the metadata's `reference_speaker` column."""
    parts = key.split("/")
    stem = Path(parts[-1]).stem
    if tier == "fake" and len(parts) >= 3:
        # fake/<lang>/<generator>/<file> -- the generator is the useful label.
        return f"{parts[2]}:{stem}"
    return stem


def _duration_ok(path: Path) -> tuple[bool, float]:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        seconds = info.frames / float(info.samplerate or 1)
    except Exception as exc:
        log.debug("could not read duration of %s: %s", path, exc)
        return False, 0.0
    return REF_MIN_SEC <= seconds <= REF_MAX_SEC, seconds


def _speech_bounds(mono, samplerate: int) -> tuple[int, int]:
    """First and last sample of speech in `mono`, as a half-open range.

    Energy in 20 ms frames, thresholded `_TRIM_TOP_DB` below the loudest frame.
    Returns `(0, len)` when the clip is silent throughout — the caller treats an
    unchanged range as "nothing to do", which is the right answer for a file
    with no detectable speech in it: `_duration_ok` already passed it, and
    guessing at where to cut a clip we cannot analyse is worse than leaving it.
    """
    import numpy as np

    frame = max(1, int(samplerate * _TRIM_FRAME_SEC))
    usable = len(mono) - len(mono) % frame
    if usable < frame:
        return 0, len(mono)
    frames = mono[:usable].reshape(-1, frame)
    energy = (frames.astype("float64") ** 2).mean(axis=1)
    peak = energy.max()
    if peak <= 0:
        return 0, len(mono)
    loud = np.nonzero(10.0 * np.log10(energy / peak + 1e-20) > -_TRIM_TOP_DB)[0]
    if loud.size == 0:
        return 0, len(mono)
    pad = int(samplerate * _TRIM_PAD_SEC)
    start = max(0, int(loud[0]) * frame - pad)
    end = min(len(mono), (int(loud[-1]) + 1) * frame + pad)
    return start, end


def trim_silence(path: Path) -> float:
    """Strip leading and trailing silence from a reference clip, in place.

    Returns the resulting duration in seconds, or 0.0 if the file could not be
    read. Idempotent: a second call finds nothing above `_TRIM_MIN_GAIN_SEC` to
    remove and returns without touching the file, which is what makes it safe to
    run on every `fetch()` rather than only on a fresh download — a resumed run
    would otherwise keep using the padded clips it had already downloaded.

    Nothing here raises. A clip that cannot be trimmed is still a usable clip.
    """
    try:
        import soundfile as sf
    except ImportError:
        return 0.0

    try:
        info = sf.info(str(path))
        samplerate = int(info.samplerate or 0)
        duration = info.frames / float(samplerate or 1)
    except Exception as exc:
        log.debug("could not inspect %s: %s", path, exc)
        return 0.0
    if not samplerate or path.suffix.lower() not in _TRIMMABLE_SUFFIXES:
        return duration

    try:
        import numpy as np

        data, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        start, end = _speech_bounds(np.ascontiguousarray(mono), samplerate)
        removed = (len(mono) - (end - start)) / float(samplerate)
        if removed < _TRIM_MIN_GAIN_SEC:
            return duration
        # Temp file then rename: a killed run must not leave a half-written
        # reference behind, because the next run would find the file present,
        # skip the download and clone from a truncated clip.
        tmp = path.with_name(path.name + ".trim")
        sf.write(str(tmp), data[start:end], samplerate,
                 subtype=info.subtype, format=info.format)
        tmp.replace(path)
    except Exception as exc:
        log.debug("could not trim %s: %s", path, exc)
        return duration

    trimmed = (end - start) / float(samplerate)
    log.debug("trimmed %s: %.2fs -> %.2fs (-%.2fs silence)",
              path.name, duration, trimmed, removed)
    return trimmed


def fetch(
    language: str,
    count: int = 1,
    *,
    seed: Optional[int] = None,
    allow_synthetic: bool = True,
    require_transcript: bool = False,
) -> list[ReferenceClip]:
    """Download up to `count` distinct reference clips for a language.

    Deterministic given `seed`, so a resumed run reuses the clips already on
    disk instead of re-downloading a fresh random set. Returns fewer than
    `count` — possibly zero — when the language has no usable references; the
    caller decides whether that means skipping the (model, language) pair.

    `require_transcript` restricts the candidates to clips whose text is known,
    for the models that cannot use a prompt without it. It narrows the pool
    rather than merely preferring, because a prompt-continuation model handed an
    untranscribed clip does not degrade — it truncates, and every clip is
    rejected downstream.
    """
    local = _fetch_local(language, count, seed)
    if local:
        return local

    entry = _index([language]).get(language) or {}
    tiers = [t for t in settings.ref_prefixes if entry.get(t)]
    if not allow_synthetic:
        tiers = [t for t in tiers if t != "fake"]
    if require_transcript:
        tiers = [t for t in tiers if t in _TRANSCRIBED_TIERS]
    if not tiers:
        log.warning("no reference audio for language %s%s", language,
                    " with a known transcript" if require_transcript else "")
        return []

    rng = random.Random(seed if seed is not None else f"refspk:{language}")
    destination = settings.refspk_dir / language
    destination.mkdir(parents=True, exist_ok=True)

    chosen: list[ReferenceClip] = []
    tried: set[str] = set()
    # Walk tiers in preference order, taking as many as each can supply before
    # dropping to a lower-quality tier.
    for tier in tiers:
        if len(chosen) >= count:
            break
        candidates = list(entry[tier])
        rng.shuffle(candidates)
        # Per tier, and counting only the keys that cost a round trip. `tried`
        # is shared across tiers so a key listed under two of them is not
        # downloaded twice, but using it as the anti-spin guard meant the guard
        # fired on the *first* clip of the second tier: English has 400 keys
        # under `real` and no transcripts for any of them, so
        # `require_transcript` skipped all 400 for free, and `pretrain-real`
        # then stopped after a single clip because 401 > 150. That is how a
        # forty-hour cloning model came to have one reference speaker.
        fetched = 0
        for key in candidates:
            if len(chosen) >= count:
                break
            if key in tried:
                continue
            if fetched > count * 25 + 50:
                # A tier with mostly-unusable clips would otherwise spin forever.
                log.warning(
                    "gave up on %s/%s after %d downloads for %d clip(s)",
                    language, tier, fetched, count,
                )
                break
            tried.add(key)
            # Before the download, not after: the manifest is already in memory
            # and skipping here costs nothing, while a clip fetched and then
            # discarded is a round trip and a write to a full disk.
            transcript = transcript_for(language, tier, key)
            if require_transcript and not transcript:
                continue
            fetched += 1
            local = destination / f"{tier}__{Path(key).name}"
            try:
                if not local.is_file():
                    s3io.with_retry(s3io.download, settings.ref_bucket, key, local)
            except Exception as exc:
                log.debug("reference download failed %s: %s", key, exc)
                continue
            ok, seconds = _duration_ok(local)
            if not ok:
                # Keep the disk clean: an unusable reference is dead weight on a
                # 250 GB volume where every gigabyte is spoken for.
                local.unlink(missing_ok=True)
                log.debug("reference %s rejected (%.1fs outside %.0f-%.0fs)",
                          key, seconds, REF_MIN_SEC, REF_MAX_SEC)
                continue
            speech = trim_silence(local)
            if speech < REF_MIN_SPEECH_SEC:
                local.unlink(missing_ok=True)
                local.with_suffix(TRANSCRIPT_SUFFIX).unlink(missing_ok=True)
                log.debug("reference %s rejected (%.1fs of speech in %.1fs)",
                          key, speech, seconds)
                continue
            clip = ReferenceClip(
                language=language, tier=tier, key=key, path=local,
                speaker=_speaker_name(tier, key), transcript=transcript,
            )
            if transcript:
                # Unconditionally, even when the sidecar exists: it is a few
                # hundred bytes, and a half-written one from a killed run would
                # otherwise poison every clip made from this reference.
                clip.transcript_path.write_text(transcript, encoding="utf-8")
            chosen.append(clip)

    if not chosen:
        log.warning("no usable reference clip for %s after %d attempts", language, len(tried))
    else:
        log.info(
            "reference clips for %s: %d from %s (%d with transcripts)",
            language, len(chosen), ",".join(sorted({c.tier for c in chosen})),
            sum(1 for c in chosen if c.transcript),
        )
    event(
        "refspk.fetched", language=language, requested=count,
        got=len(chosen), tiers=",".join(sorted({c.tier for c in chosen})),
        transcribed=sum(1 for c in chosen if c.transcript),
    )
    return chosen


def _fetch_local(language: str, count: int, seed: Optional[int | str]) -> list[ReferenceClip]:
    """Draw from the local speaker pool (`axory.refpool`) when one is built.

    Every pool clip is real speech with its transcript, so this satisfies
    `require_transcript` too. Seeded per model, so each model gets its own set
    of speakers and a resumed run gets the same set again.
    """
    from axory import refpool

    entries = refpool.sample(
        language, count, str(seed if seed is not None else f"refspk:{language}")
    )
    if not entries:
        return []
    directory = refpool.pool_dir(language)
    clips = [
        ReferenceClip(
            language=language, tier=f"local:{entry.source}", key=entry.file,
            path=directory / entry.file, speaker=entry.speaker.replace(":", "_"),
            transcript=entry.transcript,
        )
        for entry in entries
        if (directory / entry.file).is_file()
    ]
    log.info("reference clips for %s: %d from the local pool (%d speakers)",
             language, len(clips), len({c.speaker for c in clips}))
    return clips


def coverage_report(languages: Sequence[str]) -> dict[str, dict]:
    """Which languages have references, and from which tier — for the run report."""
    index = build_index(languages)
    report: dict[str, dict] = {}
    for language in languages:
        entry = index.get(language) or {}
        best = next((t for t in settings.ref_prefixes if entry.get(t)), None)
        report[language] = {
            "has_reference": bool(best),
            "best_tier": best,
            "counts": {tier: len(keys) for tier, keys in entry.items()},
            "has_transcript": bool(best) and has_transcribed_reference(language),
        }
    missing = [lang for lang, row in report.items() if not row["has_reference"]]
    if missing:
        log.warning(
            "languages with no reference speaker (cloning models will skip them): %s",
            ", ".join(sorted(missing)),
        )
    untranscribed = [
        lang for lang, row in report.items()
        if row["has_reference"] and not row["has_transcript"]
    ]
    if untranscribed:
        log.warning(
            "languages with reference audio but no transcripts (models that need "
            "prompt text will skip them): %s", ", ".join(sorted(untranscribed)),
        )
    return report
