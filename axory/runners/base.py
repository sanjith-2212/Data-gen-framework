"""The contract every TTS backend implements, plus shared plumbing.

Eighty-four models with forty-odd distinct loading conventions cannot each have
bespoke orchestration, so everything above this line — planning, validation,
upload, disk management, resume — speaks only to `Backend`. A backend takes a
batch of `SynthRequest` and returns a `SynthResult` for each, in order, and is
allowed to fail individual requests without failing the batch.

Batching is expressed in the interface rather than bolted on because it is where
most of the throughput lives: for the diffusion and LLM-based models a batch of
16 short utterances costs barely more wall-clock than one, and the operator
asked explicitly for batch inference "wherever batch inference is possible".
Backends that genuinely cannot batch inherit a loop from `SingleShotBackend`, so
callers never need to know which is which.

Global variables:
    DEFAULT_BATCH_SIZE: starting batch size before the smoke test measures one.
"""
from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from axory.logging_setup import get_logger

log = get_logger("axory.runners.base")

DEFAULT_BATCH_SIZE = 4


@dataclass(frozen=True)
class SynthRequest:
    """One utterance to speak."""

    clip_id: str
    text: str
    language: str
    seq: int = 0
    ref_audio: Optional[Path] = None
    speaker: str = "default"
    seed: int = 0

    def short(self) -> str:
        return self.text if len(self.text) <= 60 else self.text[:57] + "..."


@dataclass
class SynthResult:
    """The audio for one request, or the reason there is none."""

    clip_id: str
    samples: Optional[np.ndarray] = None
    sample_rate: int = 0
    error: str = ""
    elapsed_sec: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error == "" and self.samples is not None and self.samples.size > 0

    @property
    def duration_sec(self) -> float:
        if self.samples is None or not self.sample_rate:
            return 0.0
        return float(self.samples.size) / self.sample_rate


@dataclass
class BackendInfo:
    """What a backend advertises about itself once loaded."""

    name: str
    engine: str
    repo_id: str = ""
    sample_rate: int = 0
    supports_batch: bool = False
    supports_cloning: bool = False
    max_batch: int = DEFAULT_BATCH_SIZE
    device: str = "cuda:0"
    notes: str = ""
    extra: dict = field(default_factory=dict)


class BackendError(RuntimeError):
    """A backend failed in a way that makes the whole model unusable."""


class GatedRepoError(BackendError):
    """Weights exist but this HF token has not been granted access.

    Distinct from a generic failure because the operator's rule 14 says these
    are retried later once access is granted, rather than written off.
    """


class Backend(ABC):
    """A loaded TTS model that can turn text into audio."""

    def __init__(self, info: BackendInfo) -> None:
        self.info = info
        self._loaded = False

    # -- lifecycle ---------------------------------------------------------

    @abstractmethod
    def load(self) -> None:
        """Bring the model into memory. Must be idempotent."""

    @abstractmethod
    def close(self) -> None:
        """Release GPU memory and any subprocesses."""

    @property
    def loaded(self) -> bool:
        return self._loaded

    def __enter__(self) -> "Backend":
        if not self._loaded:
            self.load()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- inference ---------------------------------------------------------

    @abstractmethod
    def synthesize(self, requests: Sequence[SynthRequest]) -> list[SynthResult]:
        """Speak a batch. Returns one result per request, in the same order."""

    def warmup(self, language: str = "en") -> SynthResult:
        """One throwaway synthesis so the first real clip is not the slow one.

        Kernel autotuning, CUDA graph capture and lazy weight materialisation all
        happen on the first call; measuring throughput without this makes every
        model look several times slower than it is.
        """
        request = SynthRequest(
            clip_id="__warmup__",
            text=_WARMUP_TEXT.get(language, _WARMUP_TEXT["en"]),
            language=language,
        )
        started = time.time()
        result = self.synthesize([request])[0]
        log.info(
            "warmup for %s took %.2fs (%s)",
            self.info.name, time.time() - started,
            "ok" if result.ok else f"failed: {result.error[:120]}",
        )
        return result


_WARMUP_TEXT = {
    "en": "This is a short warm up sentence.",
    "zh": "这是一个简短的预热句子。",
    "hi": "यह एक छोटा वाक्य है।",
    "ja": "これは短い準備の文です。",
    "ar": "هذه جملة قصيرة للتجربة.",
    "es": "Esta es una frase corta de prueba.",
    "fr": "Ceci est une courte phrase de test.",
    "de": "Dies ist ein kurzer Testsatz.",
    "ru": "Это короткое пробное предложение.",
}


class SingleShotBackend(Backend):
    """Base for models with no batch API: implement `synthesize_one`.

    The loop still catches per-request failures, so one bad grapheme cannot
    abort the other fifteen utterances in the batch.
    """

    @abstractmethod
    def synthesize_one(self, request: SynthRequest) -> tuple[np.ndarray, int]:
        """Return (samples, sample_rate) or raise."""

    def synthesize(self, requests: Sequence[SynthRequest]) -> list[SynthResult]:
        results: list[SynthResult] = []
        for request in requests:
            started = time.time()
            try:
                samples, rate = self.synthesize_one(request)
                results.append(SynthResult(
                    clip_id=request.clip_id, samples=samples, sample_rate=int(rate),
                    elapsed_sec=time.time() - started,
                ))
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                log.warning(
                    "synthesis failed for %s (%s): %s",
                    request.clip_id, request.short(), detail,
                )
                log.debug("%s", traceback.format_exc())
                results.append(SynthResult(
                    clip_id=request.clip_id, error=detail[:500],
                    elapsed_sec=time.time() - started,
                ))
        return results


def free_gpu_memory() -> None:
    """Drop cached CUDA blocks between models.

    Two GPUs are shared by up to sixteen model instances; PyTorch's caching
    allocator will happily hold a finished model's arena forever and starve the
    next one, so this is called on every backend close.
    """
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception as exc:
        log.debug("could not free GPU memory: %s", exc)
