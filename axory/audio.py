"""Audio post-processing, validation, and FLAC encoding.

Every clip a model produces passes through here before it is allowed near S3.
The checks are deliberately about *failure modes TTS models actually have*
rather than generic audio hygiene: a model that runs off the end of its text
emits a long silent tail; one that hits an unsupported grapheme emits pure
silence; an over-driven vocoder emits a wall of clipped samples; and an
unstable autoregressive decoder emits NaNs or a screaming loop.

Output is FLAC at the model's native sample rate, as the operator specified.
Lossless matters more here than it would for a normal speech corpus: this data
trains spoof detectors, and the vocoder artifacts a detector keys on live in
exactly the high frequencies that resampling and lossy codecs destroy.

One check is about the *transcript* rather than the waveform, because the worst
failure this corpus can suffer is a clip that sounds perfectly fine and says
something other than what the metadata claims. Cloning models drift into that
whenever the reference prompt is awkward: Step-Audio-TTS-3B, given a Common
Voice reference, reads its sentence correctly and then carries on saying the
word "assistant" — audio that passes every amplitude and duration test and is
still mislabelled. Comparing the duration against what the text should take to
say catches it without an ASR pass, and catches the opposite failure (a
prompt-continuation model that truncates) at the same time.

Rejected clips are not thrown away — they go to `_rejected/` with the reason
attached, per the operator's instruction — so `validate()` returns a reason
rather than a bare boolean.

Global variables:
    SILENCE_RMS_FLOOR: below this RMS the clip counts as silent.
    REJECT_*: stable reason codes written into the rejected metadata.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from axory.config import settings
from axory.logging_setup import get_logger

log = get_logger("axory.audio")

# -60 dBFS. Genuine speech sits far above this; a "silent" TTS failure sits far
# below it. The gap is wide enough that the threshold needs no tuning per model.
SILENCE_RMS_FLOOR = 1e-3
# Leading/trailing samples quieter than this are trimmed as padding.
TRIM_RMS_FLOOR = 3e-3
# Fraction of samples at full scale that indicates a broken vocoder rather than
# a merely loud recording.
CLIP_FRACTION_LIMIT = 0.01
# Speech with essentially no amplitude variation is a tone or a stuck decoder.
MIN_DYNAMIC_RANGE = 4.0

REJECT_EMPTY = "empty_audio"
REJECT_NONFINITE = "nonfinite_samples"
REJECT_SILENT = "silent"
REJECT_TOO_SHORT = "too_short"
REJECT_TOO_LONG = "too_long"
REJECT_CLIPPED = "clipped"
REJECT_MONOTONE = "no_dynamic_range"
REJECT_BAD_RATE = "bad_sample_rate"
REJECT_WRITE_FAILED = "encode_failed"
REJECT_OVERRUN = "longer_than_text"
REJECT_TRUNCATED = "shorter_than_text"

# 150 words per minute — the same rate the plan's word budget is derived from,
# so a clip that matches its text lands near the length the planner paid for.
_SEC_PER_WORD = 0.40
# Chinese and Japanese are not word-delimited; ~4.5 characters a second is the
# usual conversational rate for both.
_SEC_PER_CJK_CHAR = 0.22
# CJK ideographs, kana, and Hangul syllables. Enough to tell a character-timed
# script from a word-timed one; exactness is not needed for a 2x tolerance band.
_CJK_BLOCKS = (
    (0x3040, 0x30FF),    # hiragana, katakana
    (0x3400, 0x4DBF),    # CJK extension A
    (0x4E00, 0x9FFF),    # CJK unified ideographs
    (0xAC00, 0xD7AF),    # Hangul syllables
    (0xF900, 0xFAFF),    # CJK compatibility ideographs
)
# How far past the expected duration a clip may run. Speaking rate varies by
# more than most people expect — an expressive model reading a short line can
# genuinely take twice as long as a flat one — so the multiplier is loose, and
# the additive floor keeps very short texts from being judged on a fraction of
# a second.
_OVERRUN_FACTOR = 2.0
_OVERRUN_FLOOR_SEC = 3.0
# Truncation is judged more cautiously: a fast model is a real thing, a clip
# that stops mid-word is not, and only a clip that is both proportionally and
# absolutely short is called truncated. The absolute term also means short
# texts are never rejected this way, which is deliberate — "Hello there." has
# no length to lose.
_TRUNCATION_FACTOR = 0.5
_TRUNCATION_MARGIN_SEC = 1.5

# Below 8 kHz nothing produces intelligible speech; above 96 kHz means the
# runner mis-reported its rate.
_MIN_RATE = 8_000
_MAX_RATE = 96_000

# A little slack over the operator's 11 s ceiling: models overshoot their text
# by a few hundred milliseconds routinely, and rejecting a 11.2 s clip that is
# otherwise perfect wastes GPU time for no gain.
_DURATION_TOLERANCE_SEC = 1.0


@dataclass(frozen=True)
class AudioStats:
    """Everything the validator measured, kept for the metadata and the logs."""

    duration_sec: float
    sample_rate: int
    channels: int
    peak: float
    rms: float
    clipped_fraction: float
    dynamic_range: float


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reason: str
    stats: Optional[AudioStats] = None
    expected_sec: float = 0.0

    @property
    def detail(self) -> str:
        if self.stats is None:
            return self.reason
        expected = f" expected={self.expected_sec:.2f}s" if self.expected_sec else ""
        return (
            f"{self.reason} (dur={self.stats.duration_sec:.2f}s{expected} "
            f"sr={self.stats.sample_rate} peak={self.stats.peak:.3f} "
            f"rms={self.stats.rms:.5f} clip={self.stats.clipped_fraction:.4f})"
        )


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Collapse to mono. TTS output is monophonic even when shaped (n, 2)."""
    array = np.asarray(samples)
    if array.ndim == 1:
        return array
    if array.ndim == 2:
        # Runners disagree on layout; the short axis is the channel axis.
        axis = 0 if array.shape[0] < array.shape[1] else 1
        return array.mean(axis=axis)
    return array.reshape(-1)


def normalise_dtype(samples: np.ndarray) -> np.ndarray:
    """Convert any integer or float layout to float32 in [-1, 1]."""
    array = np.asarray(samples)
    if array.dtype == np.float32:
        return array
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        scale = float(max(abs(info.min), info.max))
        return (array.astype(np.float32) / scale)
    return array.astype(np.float32)


def trim_silence(samples: np.ndarray, sample_rate: int, keep_ms: int = 60) -> np.ndarray:
    """Trim silent head and tail, leaving a short natural-sounding margin.

    A hard cut at the first loud sample clips the onset of a plosive; keeping
    ~60 ms preserves it. The long silent tails that autoregressive models
    produce are the main thing being removed here, and they are the single
    biggest source of wasted bytes in a multi-terabyte corpus.
    """
    if samples.size == 0:
        return samples
    window = max(1, int(sample_rate * 0.01))  # 10 ms frames
    frame_count = samples.size // window
    if frame_count < 2:
        return samples
    frames = samples[: frame_count * window].reshape(frame_count, window)
    energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    loud = np.nonzero(energy > TRIM_RMS_FLOOR)[0]
    if loud.size == 0:
        return samples
    margin = max(1, int(keep_ms / 10))
    start = max(0, int(loud[0]) - margin) * window
    end = min(frame_count, int(loud[-1]) + 1 + margin) * window
    return samples[start:end]


def measure(samples: np.ndarray, sample_rate: int, channels: int = 1) -> AudioStats:
    finite = samples[np.isfinite(samples)] if samples.size else samples
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    rms = float(np.sqrt(np.mean(finite.astype(np.float64) ** 2))) if finite.size else 0.0
    clipped = (
        float(np.mean(np.abs(finite) >= 0.999)) if finite.size else 0.0
    )
    # Peak-to-RMS (crest factor) in dB: speech is roughly 10-20 dB, a pure tone
    # or a stuck decoder is near 3 dB.
    dynamic = 20.0 * math.log10(peak / rms) if rms > 0 and peak > 0 else 0.0
    return AudioStats(
        duration_sec=samples.size / float(sample_rate or 1),
        sample_rate=int(sample_rate),
        channels=int(channels),
        peak=peak,
        rms=rms,
        clipped_fraction=clipped,
        dynamic_range=dynamic,
    )


def _is_cjk(char: str) -> bool:
    point = ord(char)
    return any(low <= point <= high for low, high in _CJK_BLOCKS)


def expected_speech_sec(text: str) -> float:
    """Roughly how long `text` should take to say, in seconds.

    Mixed scripts are handled additively rather than by picking one rate for the
    whole string: a Japanese sentence with an English product name in it is
    common in this corpus, and charging the Latin run at the character rate
    would put the estimate out by a factor of three. Returns 0.0 for text with
    nothing speakable in it, which the caller reads as "cannot judge".
    """
    cjk = 0
    latin: list[str] = []
    token: list[str] = []
    for char in text:
        if _is_cjk(char):
            cjk += 1
            if token:
                latin.append("".join(token))
                token = []
        elif char.isspace():
            if token:
                latin.append("".join(token))
                token = []
        else:
            token.append(char)
    if token:
        latin.append("".join(token))
    # Bare punctuation is not a word; "—" between clauses would otherwise buy
    # the clip an extra 0.4 s of allowance.
    words = sum(1 for word in latin if any(ch.isalnum() for ch in word))
    return cjk * _SEC_PER_CJK_CHAR + words * _SEC_PER_WORD


def validate(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_sec: float = 0.0,
    max_sec: float = 0.0,
    text: str = "",
) -> ValidationResult:
    """Decide whether a clip is usable, and if not, exactly why.

    `text` is what the clip is supposed to say. Supplying it enables the
    duration-against-transcript check; omitting it leaves every other check
    unchanged, so callers that do not have the text are not penalised.
    """
    min_sec = min_sec or settings.min_clip_sec
    max_sec = (max_sec or settings.max_clip_sec) + _DURATION_TOLERANCE_SEC

    if samples is None or samples.size == 0:
        return ValidationResult(False, REJECT_EMPTY)
    if not (_MIN_RATE <= sample_rate <= _MAX_RATE):
        return ValidationResult(
            False, REJECT_BAD_RATE, measure(samples, max(sample_rate, 1))
        )
    if not np.all(np.isfinite(samples)):
        return ValidationResult(False, REJECT_NONFINITE, measure(samples, sample_rate))

    stats = measure(samples, sample_rate)
    if stats.rms < SILENCE_RMS_FLOOR:
        return ValidationResult(False, REJECT_SILENT, stats)
    if stats.duration_sec < min_sec:
        return ValidationResult(False, REJECT_TOO_SHORT, stats)
    if stats.duration_sec > max_sec:
        return ValidationResult(False, REJECT_TOO_LONG, stats)
    if stats.clipped_fraction > CLIP_FRACTION_LIMIT:
        return ValidationResult(False, REJECT_CLIPPED, stats)
    if stats.dynamic_range < MIN_DYNAMIC_RANGE:
        return ValidationResult(False, REJECT_MONOTONE, stats)

    expected = expected_speech_sec(text)
    if expected > 0.0:
        ceiling = max(expected * _OVERRUN_FACTOR, expected + _OVERRUN_FLOOR_SEC)
        if stats.duration_sec > ceiling:
            return ValidationResult(False, REJECT_OVERRUN, stats, expected)
        if (stats.duration_sec < expected * _TRUNCATION_FACTOR
                and stats.duration_sec < expected - _TRUNCATION_MARGIN_SEC):
            return ValidationResult(False, REJECT_TRUNCATED, stats, expected)
    return ValidationResult(True, "ok", stats, expected)


def peak_normalise(samples: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale to a consistent peak without touching dynamics.

    Deliberately *not* loudness normalisation: LUFS matching would smooth over
    per-model level differences, and those differences are part of the
    generator's fingerprint that this dataset exists to capture.
    """
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 0.0 or peak <= target_peak:
        return samples
    return (samples * (target_peak / peak)).astype(np.float32)


def write_flac(samples: np.ndarray, sample_rate: int, path: Path) -> int:
    """Encode to FLAC at the native rate. Returns the file size in bytes.

    Written to a `.part` file and renamed, so a crash mid-encode can never leave
    a truncated FLAC that later looks like a finished clip to the resume logic.
    """
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        # PCM_16 keeps files small; TTS output has nowhere near 24-bit dynamic
        # range, so the extra byte per sample would store only dither.
        sf.write(str(tmp), samples, int(sample_rate), format="FLAC", subtype="PCM_16")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path.stat().st_size


def prepare(
    samples: np.ndarray,
    sample_rate: int,
    *,
    trim: bool = True,
    normalise: bool = True,
) -> tuple[np.ndarray, int]:
    """Full clean-up chain: mono, float32, trimmed, peak-normalised."""
    audio = normalise_dtype(to_mono(samples))
    if trim:
        audio = trim_silence(audio, sample_rate)
    if normalise:
        audio = peak_normalise(audio)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sample_rate)


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono(data), int(rate)


def duration_of(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / float(info.samplerate or 1)
