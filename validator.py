"""Audio validation + standardization (brief §5).

Two stages, deliberately kept separate: `validate` only ever reads and reports; it never
mutates the raw file, so a rejected sample's original bytes are still exactly what the
model produced when it lands in quarantine/. `standardize` is only called after a pass
and produces a second, derived file — the raw original is never overwritten in place.

ASR-based transcript-alignment and language-verification checks are deferred: they need
a chosen STT model and are a separate milestone, not a partial/half check here.

Classes:
    ValidationResult: Everything measured about one file — duration, rate,
        channels, peak, RMS, clipping and silence percentages — plus whether it
        passed and the list of reasons it didn't. Returned whether or not the
        file is usable, so a quarantine record can say precisely what was wrong.

Global variables:
    Rejection thresholds, deliberately conservative so the POC doesn't
    quarantine everything on day one:
      MIN_DURATION_SEC / MAX_DURATION_SEC: Allowed clip length in seconds.
      MAX_CLIPPING_PCT: Percent of samples allowed at or near full scale.
      MAX_SILENCE_PCT: Percent of samples allowed below the silence threshold.
      SILENCE_RMS_THRESHOLD: Normalized RMS under which a window counts as
        silent.
      MIN_OVERALL_RMS: Whole-file RMS under which audio is "empty or silent".

    Standardization target, applied only after a file passes:
      STANDARD_SAMPLE_RATE: 16 kHz.
      STANDARD_CHANNELS: Mono.
      STANDARD_SAMPLE_WIDTH_BITS: 16-bit PCM.
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

# Thresholds — tune these once real generation output is in hand; they're deliberately
# conservative so the POC doesn't quarantine everything on day one.
MIN_DURATION_SEC = float(os.getenv("MIN_DURATION_SEC", "0.3"))
# A genuine single spoken word is naturally well under the multi-word floor
# above (which exists to catch truncated/failed synthesis, not to force
# padding) — enforcing the same 5s minimum here would mean either rejecting
# real single-word audio outright or repeating the word many times to pad
# duration, which defeats the point of a "single word" sample.
SINGLE_WORD_MIN_DURATION_SEC = float(os.getenv("SINGLE_WORD_MIN_DURATION_SEC", "0.2"))
# Near-silent/filler content ("um", "mm-hmm", brief hesitations) is meant to be
# short by design — the same 5s floor built for full-sentence utterances was
# quarantining otherwise-valid short filler recordings (observed: real audio,
# correct content, rejected purely for being 2-4s instead of 5s+), wasting
# real successful generations rather than catching actually-broken synthesis.
NEAR_SILENT_MIN_DURATION_SEC = float(os.getenv("NEAR_SILENT_MIN_DURATION_SEC", "1.0"))
MAX_DURATION_SEC = float(os.getenv("MAX_DURATION_SEC", "60.0"))
# The universal MAX_DURATION_SEC above is sized for full sentences and is far
# too loose to catch a broken single-word render — observed live: the same
# model produced "no" as an 11.7s clip (real single words in the same batch
# ran 0.5-2.3s), which passed clean because 11.7 is nowhere near 60. A single
# spoken word — even a slow, multi-syllable one in another language — has no
# legitimate reason to run past a few seconds.
SINGLE_WORD_MAX_DURATION_SEC = float(os.getenv("SINGLE_WORD_MAX_DURATION_SEC", "4.0"))
MAX_CLIPPING_PCT = 1.0        # % of samples at/near full-scale
MAX_SILENCE_PCT = 60.0        # % of samples below the silence threshold
NEAR_SILENT_MAX_SILENCE_PCT = 95.0
SILENCE_RMS_THRESHOLD = 1e-4  # normalized RMS below this = effectively silent
MIN_OVERALL_RMS = 5e-4        # whole-file RMS below this = "empty or silent audio"
NEAR_SILENT_MIN_OVERALL_RMS = 1e-8  # near-silent clips may be very quiet but not empty

STANDARD_SAMPLE_RATE = 16000
STANDARD_CHANNELS = 1
STANDARD_SAMPLE_WIDTH_BITS = 16


@dataclass
class ValidationResult:
    """Measurements and verdict for one audio file.

    Always returned, pass or fail, so a quarantined sample carries the numbers
    that explain the decision. `readable` False means the file couldn't be
    decoded at all, in which case the measurements stay at their defaults and
    `failure_reasons` says why.
    """

    readable: bool
    duration_sec: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    dtype: str = ""
    peak_amplitude: float = 0.0
    rms: float = 0.0
    clipping_pct: float = 0.0
    silence_pct: float = 0.0
    has_nan_or_inf: bool = False
    passed: bool = False
    failure_reasons: List[str] = field(default_factory=list)


def _to_float(audio: np.ndarray) -> np.ndarray:
    if np.issubdtype(audio.dtype, np.integer):
        max_val = np.iinfo(audio.dtype).max
        return audio.astype(np.float64) / max_val
    return audio.astype(np.float64)


def validate_audio(path: str, utterance_kind: Optional[str] = None) -> ValidationResult:
    reasons: List[str] = []
    kind = (utterance_kind or "normal").lower()
    max_silence_pct = NEAR_SILENT_MAX_SILENCE_PCT if kind == "near_silent" else MAX_SILENCE_PCT
    min_overall_rms = NEAR_SILENT_MIN_OVERALL_RMS if kind == "near_silent" else MIN_OVERALL_RMS
    if kind == "single":
        min_duration_sec = SINGLE_WORD_MIN_DURATION_SEC
        max_duration_sec = SINGLE_WORD_MAX_DURATION_SEC
    elif kind == "near_silent":
        min_duration_sec = NEAR_SILENT_MIN_DURATION_SEC
        max_duration_sec = MAX_DURATION_SEC
    else:
        min_duration_sec = MIN_DURATION_SEC
        max_duration_sec = MAX_DURATION_SEC

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return ValidationResult(readable=False, failure_reasons=["file missing or empty"])

    try:
        sample_rate, audio = wavfile.read(path)
    except Exception as exc:
        return ValidationResult(readable=False, failure_reasons=[f"corrupted/unreadable: {exc}"])

    if audio.size == 0:
        return ValidationResult(readable=True, sample_rate=sample_rate,
                                 failure_reasons=["empty waveform"])

    channels = 1 if audio.ndim == 1 else audio.shape[1]
    duration = len(audio) / float(sample_rate)
    float_audio = _to_float(audio)

    has_nan_or_inf = bool(np.isnan(float_audio).any() or np.isinf(float_audio).any())
    if has_nan_or_inf:
        reasons.append("NaN or infinite waveform values")

    clean = float_audio[np.isfinite(float_audio)] if has_nan_or_inf else float_audio
    peak = float(np.max(np.abs(clean))) if clean.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(clean)))) if clean.size else 0.0

    clipping_pct = float(np.mean(np.abs(clean) >= 0.999) * 100) if clean.size else 0.0

    frame_len = max(int(sample_rate * 0.02), 1)  # 20ms frames for a silence ratio
    n_frames = max(len(clean) // frame_len, 1)
    frames = clean[: n_frames * frame_len].reshape(n_frames, frame_len) if clean.size else clean
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1)) if frames.size else np.array([0.0])
    silence_pct = float(np.mean(frame_rms < SILENCE_RMS_THRESHOLD) * 100)

    if duration < min_duration_sec:
        reasons.append(f"duration {duration:.3f}s below minimum {min_duration_sec}s")
    if duration > max_duration_sec:
        reasons.append(f"duration {duration:.3f}s exceeds maximum {max_duration_sec}s")
    if rms < min_overall_rms:
        reasons.append(f"empty or silent audio (rms={rms:.6f})")
    if clipping_pct > MAX_CLIPPING_PCT:
        reasons.append(f"excessive clipping ({clipping_pct:.2f}% of samples)")
    if silence_pct > max_silence_pct:
        reasons.append(f"silence percentage too high ({silence_pct:.1f}%)")

    return ValidationResult(
        readable=True,
        duration_sec=round(duration, 3),
        sample_rate=int(sample_rate),
        channels=channels,
        dtype=str(audio.dtype),
        peak_amplitude=round(peak, 6),
        rms=round(rms, 6),
        clipping_pct=round(clipping_pct, 3),
        silence_pct=round(silence_pct, 3),
        has_nan_or_inf=has_nan_or_inf,
        passed=(len(reasons) == 0),
        failure_reasons=reasons,
    )


def standardize_audio(
    src_path: str,
    dst_path: str,
    target_sample_rate: int = STANDARD_SAMPLE_RATE,
) -> dict:
    """Resamples to mono / target_sample_rate / 16-bit PCM and writes dst_path.
    Never touches src_path — the raw original stays exactly as generated.
    """
    sample_rate, audio = wavfile.read(src_path)
    float_audio = _to_float(audio)

    if float_audio.ndim > 1:
        float_audio = float_audio.mean(axis=1)

    if sample_rate != target_sample_rate:
        g = gcd(target_sample_rate, sample_rate)
        up, down = target_sample_rate // g, sample_rate // g
        float_audio = resample_poly(float_audio, up, down)

    float_audio = np.clip(float_audio, -1.0, 1.0)
    pcm16 = (float_audio * 32767.0).astype(np.int16)

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    wavfile.write(dst_path, target_sample_rate, pcm16)

    return {
        "sample_rate": target_sample_rate,
        "channels": 1,
        "duration_sec": round(len(pcm16) / target_sample_rate, 3),
        "path": dst_path,
    }
