"""A fake TTS model, for testing everything that is not the model.

The orchestration around synthesis — subprocess protocol, batch dispatch,
instance restart, validation, FLAC encoding, metadata rows, S3 upload, ledger
resume, disk back-pressure — is where the bugs that cost a whole run live, and
none of it needs a real model to exercise. Loading an actual TTS repo to test
the upload path would take minutes, gigabytes of disk and a GPU, so every one of
those tests would end up being run once and then skipped.

`SineBackend` produces plausible audio in microseconds: a decaying tone whose
pitch and length derive from the text, so different utterances give genuinely
different files and a mix-up shows up as a wrong duration rather than an
identical byte stream. It can also be told to fail, hang or crash on cue, which
is the only practical way to test that a wedged instance is detected and
replaced.

Global variables:
    FAKE_SAMPLE_RATE: 24 kHz, matching the most common real codec rate.
"""
from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np

from axory.logging_setup import get_logger
from axory.runners.base import (
    BackendError,
    BackendInfo,
    GatedRepoError,
    SingleShotBackend,
    SynthRequest,
)

log = get_logger("axory.runners.selftest")

FAKE_SAMPLE_RATE = 24000

_WORDS_PER_SECOND = 2.5     # matches the 150 wpm the plan budgets against
_BASE_FREQ_HZ = 110.0


class SineBackend(SingleShotBackend):
    """Deterministic synthetic audio, with optional injected failures.

    Failure injection is driven by the spec so a test can ask for it without
    monkey-patching across a process boundary:

        fail_every:   every Nth clip returns an error
        silent_every: every Nth clip is near-silence, so validation rejects it
        crash_after:  the process exits hard after N clips
        hang_after:   the process stops answering after N clips
        load_error:   `load()` raises (use "gated" to raise GatedRepoError)
        latency_sec:  per-clip sleep, to simulate a slow model
    """

    def __init__(self, spec: dict) -> None:
        super().__init__(BackendInfo(
            name=spec.get("name", "selftest"),
            engine="selftest",
            repo_id=spec.get("repo_id", "local/selftest"),
            sample_rate=FAKE_SAMPLE_RATE,
            supports_batch=False,
            supports_cloning=True,
            max_batch=int(spec.get("max_batch", 8)),
            device=spec.get("device", "cpu"),
            notes="synthetic audio; not a real model",
        ))
        self.spec = spec
        self.fail_every = int(spec.get("fail_every", 0))
        self.silent_every = int(spec.get("silent_every", 0))
        self.crash_after = int(spec.get("crash_after", 0))
        self.hang_after = int(spec.get("hang_after", 0))
        self.load_error = str(spec.get("load_error", ""))
        self.latency_sec = float(spec.get("latency_sec", 0.0))
        self.count = 0

    def load(self) -> None:
        if self.load_error:
            if self.load_error == "gated":
                raise GatedRepoError(
                    f"{self.info.repo_id} is gated for this token (injected)"
                )
            raise BackendError(f"injected load failure: {self.load_error}")
        time.sleep(float(self.spec.get("load_sec", 0.0)))
        self._loaded = True
        log.info("selftest backend %s ready", self.info.name)

    def close(self) -> None:
        self._loaded = False

    def synthesize_one(self, request: SynthRequest) -> tuple[np.ndarray, int]:
        if not self._loaded:
            raise BackendError("selftest backend used before load()")
        self.count += 1

        if self.crash_after and self.count > self.crash_after:
            log.warning("selftest backend crashing on purpose after %d clips", self.count)
            os._exit(9)
        if self.hang_after and self.count > self.hang_after:
            log.warning("selftest backend hanging on purpose after %d clips", self.count)
            time.sleep(1e9)
        if self.fail_every and self.count % self.fail_every == 0:
            raise BackendError(f"injected synthesis failure on clip {self.count}")
        if self.latency_sec:
            time.sleep(self.latency_sec)
        if self.silent_every and self.count % self.silent_every == 0:
            # Audio that exists but is not speech: exercises the rejection path,
            # which is different from a synthesis error and must not be lost.
            return np.zeros(int(2.0 * FAKE_SAMPLE_RATE), dtype=np.float32), FAKE_SAMPLE_RATE

        words = max(1, len(request.text.split()))
        seconds = min(11.0, max(0.6, words / _WORDS_PER_SECOND))
        t = np.arange(int(seconds * FAKE_SAMPLE_RATE), dtype=np.float32) / FAKE_SAMPLE_RATE

        # Pitch from a hash of the text so two different utterances are never
        # byte-identical; an envelope and a harmonic so the result survives the
        # silence, clipping and dynamic-range checks in `axory.audio`.
        offset = (hash(request.text) % 400) / 400.0
        freq = _BASE_FREQ_HZ * (1.0 + offset)
        envelope = np.exp(-t / max(0.5, seconds)) * (1.0 - np.exp(-t * 40.0))
        wave = (
            0.45 * np.sin(2 * np.pi * freq * t)
            + 0.18 * np.sin(2 * np.pi * freq * 2 * t)
            + 0.02 * np.sin(2 * np.pi * 6.0 * t)
        )
        return (wave * envelope).astype(np.float32), FAKE_SAMPLE_RATE

    def synthesize(self, requests: Sequence[SynthRequest]):
        return super().synthesize(requests)


def spec(name: str = "selftest", staging_dir: str = "/tmp", **overrides) -> dict:
    """Build a worker spec for the fake backend."""
    base = {
        "name": name,
        "repo_id": "local/selftest",
        "engine": "selftest",
        "framework": "none",
        "staging_dir": staging_dir,
        "device": "cpu",
        "supports_cloning": True,
    }
    base.update(overrides)
    return base
