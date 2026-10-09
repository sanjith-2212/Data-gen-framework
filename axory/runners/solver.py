"""Backend that loads arbitrary Hugging Face TTS repos via the legacy solver.

The previous pipeline in this repository contains `hf_tts_solver.py`: a hardened,
79 KB resolver that already knows how to coax a WAV out of a Hub repo it has
never seen — cached recipes, the `transformers` pipeline, a generic
AutoProcessor path, isolated per-model virtualenvs, espeak healing, git-source
fallbacks, gated-repo detection, and LLM-authored recipes as a last resort. The
operator chose "new parallel pipeline, reuse hardened parts", and this is the
part most worth reusing: rewriting forty engine adapters from scratch would
reproduce months of accumulated fixes, badly.

This module is a thin adapter, not a fork. The legacy code is imported from the
repository root and left untouched; everything here is about translating between
its conventions (writes a WAV to a path, `voice_id`/`language="Auto"` keyword
arguments, prints progress) and ours (returns arrays, structured logging,
typed errors).

One legacy behaviour is deliberately overridden: it caches at most
`MAX_WARM_TTS_BACKENDS` warm models process-wide. That is right for a single
worker, but here each model instance owns its own process, so the cap is set to
one and eviction is our job.

Global variables:
    LEGACY_ROOT: repository root, prepended to sys.path for the legacy imports.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from axory.config import settings
from axory.logging_setup import get_logger
from axory.runners.base import (
    DEFAULT_BATCH_SIZE,
    BackendError,
    BackendInfo,
    GatedRepoError,
    SingleShotBackend,
    SynthRequest,
    SynthResult,
    free_gpu_memory,
)

log = get_logger("axory.runners.solver")

LEGACY_ROOT = settings.repo_root

# How many whole-batch failures before this instance stops trying the batch
# path. Two rather than one because the first can be a bad utterance; a second
# means the recipe's batch implementation does not work here, and every further
# attempt costs a doubled batch — once batched, once again in the fallback loop.
MAX_BATCH_FAILURES = 2

_GATED_MARKERS = (
    "gated", "awaiting a review", "access to model", "401 client error",
    "403 client error", "you must be authenticated", "restricted and you are not",
)


def _import_legacy() -> Any:
    """Import `hf_tts_solver` from the repository root, once."""
    root = str(LEGACY_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import hf_tts_solver  # noqa: PLC0415  (deliberately deferred and path-dependent)

    return hf_tts_solver


def _looks_gated(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _GATED_MARKERS)


class SolverBackend(SingleShotBackend):
    """One Hub repo, loaded through the legacy solver.

    A recipe may define `synthesize_batch` alongside `synthesize`; when it does,
    the whole batch crosses into the model as one call and this class only
    collects the resulting WAVs. When it does not — which is most of the
    catalog — `SingleShotBackend`'s loop over `synthesize_one` runs instead, so
    a recipe never has to know which mode it is in.

    The distinction is worth the plumbing because the two modes fail
    differently. A loop turns one bad utterance into one failed clip; a batched
    `generate()` either produces N files or raises once for all of them. So a
    whole-batch exception falls back to the loop for that batch rather than
    failing N clips, and after `MAX_BATCH_FAILURES` such falls the instance
    stops offering the batch path at all.
    """

    def __init__(
        self,
        *,
        name: str,
        repo_id: str,
        device: str = "cuda:0",
        voice_id: str = "default",
        language_hint: str = "Auto",
        supports_cloning: bool = False,
        needs_ref_text: bool = False,
    ) -> None:
        super().__init__(BackendInfo(
            name=name, engine="solver", repo_id=repo_id, device=device,
            supports_batch=False, supports_cloning=supports_cloning, max_batch=1,
        ))
        self.repo_id = repo_id
        self.voice_id = voice_id
        self.language_hint = language_hint
        self.needs_ref_text = needs_ref_text
        self._solver: Any = None
        self._resolved: Optional[dict] = None
        self._scratch: Optional[Path] = None
        self._batch_fn: Optional[Any] = None
        self._batch_failures = 0

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        if self._loaded:
            return
        started = time.time()
        self._solver = _import_legacy()

        # One warm backend per process: each instance is its own process here,
        # so the legacy multi-model cache only wastes VRAM.
        os.environ.setdefault("MAX_WARM_TTS_BACKENDS", "1")
        if settings.hf_token:
            os.environ.setdefault("HF_TOKEN", settings.hf_token)

        self._export_probe_voice()

        log.info("resolving backend for %s (%s)", self.info.name, self.repo_id)
        try:
            self._resolved = self._solver.resolve_tts_backend(self.repo_id)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if _looks_gated(message):
                raise GatedRepoError(
                    f"{self.repo_id} is gated for this token: {message}"[:600]
                ) from exc
            raise BackendError(
                f"could not resolve {self.repo_id}: {message}"[:600]
            ) from exc

        kind = (self._resolved or {}).get("kind", "unknown")
        self.info.extra["kind"] = kind
        self._scratch = Path(tempfile.mkdtemp(prefix="axory-synth-", dir=settings.staging_dir))

        self._batch_fn = (self._resolved or {}).get("synthesize_batch")
        if callable(self._batch_fn):
            declared = int((self._resolved or {}).get("max_batch") or 0)
            self.info.supports_batch = True
            self.info.max_batch = declared or DEFAULT_BATCH_SIZE
            self.info.extra["batched"] = True
            log.info("%s exposes real batch synthesis (max_batch=%d)",
                     self.info.name, self.info.max_batch)
        else:
            self._batch_fn = None

        self._loaded = True
        log.info(
            "loaded %s via %s in %.1fs", self.info.name, kind, time.time() - started
        )

    def _export_probe_voice(self) -> None:
        """Give the solver's load-time probe a real reference clip to clone from.

        The probe is the gate every tier has to pass, and for a zero-shot cloning
        model "default" is not a voice — it is a missing required input. Handing
        the probe the same kind of clip generation will hand it is the difference
        between resolving the model and recording it as broken.

        English because the probe sentence is English and every tier of the MLAAD
        bucket has English references; the model's own language hint is only
        consulted if that somehow comes up empty. A failure here is not fatal —
        the probe simply runs as it did before.
        """
        if not self.info.supports_cloning:
            return
        from axory import refspeakers  # noqa: PLC0415  (S3 import, load path only)

        candidates = ["en"]
        if self.language_hint not in {"Auto", "per-request", "en", ""}:
            candidates.append(self.language_hint)
        # A profile with a local speaker pool (the Hindi run) may have no
        # English references at all; its own language goes first then.
        from axory import refpool  # noqa: PLC0415

        local = [d.parent.name for d in settings.refspk_dir.glob("*/pool")
                 if refpool.index_path(d.parent.name).is_file()]
        candidates = local + [c for c in candidates if c not in local]
        # Transcribed first for the prompt-continuation models. Handing one of
        # those an untranscribed clip is not a milder version of the same probe:
        # it cannot tell where the prompt ends, so the output truncates and the
        # model resolves as broken. `generate` and `smoke` already ask this way;
        # resolve did not, which is why MARS5 and F5-TTS probed with a clip from
        # `real` and "0 with transcripts".
        attempts = [True, False] if self.needs_ref_text else [False]
        for want_transcript in attempts:
            for language in candidates:
                try:
                    clips = refspeakers.fetch(
                        language, 1, require_transcript=want_transcript,
                    )
                except Exception as exc:
                    log.warning("probe reference for %s unavailable: %s", language, exc)
                    continue
                if clips:
                    os.environ["AXORY_PROBE_VOICE_ID"] = str(clips[0].path)
                    log.info(
                        "probing %s with reference %s%s", self.info.name,
                        clips[0].path.name,
                        "" if clips[0].transcript else " (no transcript)",
                    )
                    if self.needs_ref_text and not want_transcript:
                        # Not fatal, but it will look like a model bug when the
                        # clip comes back truncated, so say why here.
                        log.warning(
                            "%s wants the prompt's transcript and none of the "
                            "reference tiers for %s carry one; probing anyway",
                            self.info.name, ",".join(candidates),
                        )
                    return
        log.warning("%s clones voices but no probe reference could be fetched",
                    self.info.name)

    def close(self) -> None:
        if self._resolved is not None and self._solver is not None:
            try:
                self._solver.drop_resolved_backend(self.repo_id)
            except Exception as exc:
                log.debug("drop_resolved_backend(%s) failed: %s", self.repo_id, exc)
        self._resolved = None
        self._loaded = False
        if self._scratch is not None:
            import shutil

            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
        free_gpu_memory()

    # -- inference ---------------------------------------------------------

    def _voice_for(self, request: SynthRequest) -> str:
        # The legacy contract passes the reference clip through `voice_id` when
        # the recipe supports cloning; recipes that ignore it fall back to their
        # own default speaker, which is the right degradation.
        if request.ref_audio is not None:
            return str(request.ref_audio)
        return request.speaker or self.voice_id

    def _language_for(self, request: SynthRequest) -> str:
        if self.language_hint == "per-request":
            return request.language
        return self.language_hint

    def _read_scratch(self, out_wav: Path, rate: Any) -> tuple[np.ndarray, int]:
        """Load one WAV the recipe just wrote, then delete it.

        Raises `BackendError` for the two ways a recipe reports failure without
        raising: no file at all, and a header-only file. 256 bytes is under any
        real utterance and over every empty RIFF container seen so far.
        """
        if not out_wav.is_file() or out_wav.stat().st_size < 256:
            out_wav.unlink(missing_ok=True)
            raise BackendError("backend produced no usable audio file")

        try:
            import soundfile as sf

            samples, file_rate = sf.read(str(out_wav), dtype="float32", always_2d=False)
        finally:
            # The WAV is scratch; the pipeline re-encodes to FLAC downstream and
            # the disk cannot afford two copies of every clip.
            out_wav.unlink(missing_ok=True)

        sample_rate = int(rate or file_rate or 0)
        if sample_rate < 1000:
            sample_rate = int(file_rate)
        if not self.info.sample_rate:
            self.info.sample_rate = sample_rate
        return samples, sample_rate

    def synthesize(self, requests: Sequence[SynthRequest]) -> list[SynthResult]:
        """Speak a batch, through the recipe's batch path where there is one.

        Single-request calls go straight to the loop: the batch path costs an
        extra protocol round trip and a list allocation to do exactly what
        `synthesize_one` does, and the warmup and the smoke ladder's first rung
        are both batches of one.
        """
        if self._batch_fn is None or len(requests) < 2:
            return super().synthesize(requests)

        started = time.time()
        try:
            return self._synthesize_batched(list(requests), started)
        except GatedRepoError:
            raise
        except Exception as exc:
            self._batch_failures += 1
            log.warning(
                "%s: batch of %d failed as a whole (%s: %s); re-running it one "
                "clip at a time (%d/%d)",
                self.info.name, len(requests), type(exc).__name__,
                str(exc)[:200], self._batch_failures, MAX_BATCH_FAILURES,
            )
            if self._batch_failures >= MAX_BATCH_FAILURES:
                log.error(
                    "%s: disabling the batch path for this instance; the recipe's "
                    "synthesize_batch has failed %d times",
                    self.info.name, self._batch_failures,
                )
                self._batch_fn = None
                self.info.supports_batch = False
            return super().synthesize(requests)

    def _synthesize_batched(
        self, requests: list[SynthRequest], started: float
    ) -> list[SynthResult]:
        """One call into the recipe for the whole batch, then collect the files.

        Per-clip elapsed time is the batch's wall clock divided by its size.
        That is a fiction for any one clip, but it is the only honest thing to
        report: inside a padded `generate()` no clip has a duration of its own,
        and the alternative — attributing the full batch time to each clip —
        would make a batch of sixteen look sixteen times slower than the loop it
        replaced.
        """
        if not self._loaded or self._resolved is None:
            raise BackendError(f"{self.info.name} used before load()")

        scratch = self._scratch
        assert scratch is not None
        out_wavs = [scratch / f"{r.clip_id}.wav" for r in requests]
        try:
            rates = self._batch_fn(  # type: ignore[misc]
                self._resolved["runtime"],
                [r.text for r in requests],
                [str(path) for path in out_wavs],
                voice_ids=[self._voice_for(r) for r in requests],
                languages=[self._language_for(r) for r in requests],
            )
        except Exception as exc:
            for path in out_wavs:
                path.unlink(missing_ok=True)
            message = f"{type(exc).__name__}: {exc}"
            if _looks_gated(message):
                raise GatedRepoError(message[:500]) from exc
            raise

        if not isinstance(rates, (list, tuple)):
            rates = [rates] * len(requests)
        rates = list(rates) + [None] * max(0, len(requests) - len(rates))

        share = (time.time() - started) / max(1, len(requests))
        results: list[SynthResult] = []
        for request, out_wav, rate in zip(requests, out_wavs, rates):
            try:
                samples, sample_rate = self._read_scratch(out_wav, rate)
                results.append(SynthResult(
                    clip_id=request.clip_id, samples=samples,
                    sample_rate=sample_rate, elapsed_sec=share,
                ))
            except Exception as exc:
                # One missing file out of sixteen is that clip's problem, not
                # the batch's; failing the batch here would send fifteen good
                # clips back through the loop to be generated a second time.
                detail = f"{type(exc).__name__}: {exc}"
                log.warning("batched synthesis produced nothing for %s: %s",
                            request.clip_id, detail)
                results.append(SynthResult(
                    clip_id=request.clip_id, error=detail[:500], elapsed_sec=share,
                ))
        return results

    def synthesize_one(self, request: SynthRequest) -> tuple[np.ndarray, int]:
        if not self._loaded or self._resolved is None:
            raise BackendError(f"{self.info.name} used before load()")

        out_wav = self._scratch / f"{request.clip_id}.wav"  # type: ignore[operator]
        voice = self._voice_for(request)
        language = self._language_for(request)
        try:
            rate = self._resolved["synthesize"](
                self._resolved["runtime"], request.text, str(out_wav),
                voice_id=voice, language=language,
            )
        except Exception as exc:
            out_wav.unlink(missing_ok=True)
            message = f"{type(exc).__name__}: {exc}"
            if _looks_gated(message):
                raise GatedRepoError(message[:500]) from exc
            raise

        return self._read_scratch(out_wav, rate)
