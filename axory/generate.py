"""The generation loop: plan slices in, uploaded clips out.

Everything else in this package is a component; this is the part that decides
what happens next. It walks the frozen plan model by model, and for each model
slice by slice, pulling transcript lines from the corpus pools, handing them to
a fleet of model instances, and pushing finished audio at S3 fast enough that
the 242 GB disk never becomes the bottleneck.

Four rules from the operator shape the control flow, and each is enforced in
exactly one place so it cannot drift:

* Stop on target (rule 11). Accepted audio seconds are summed from the ledger,
  never from an in-memory counter, so a resumed run cannot overshoot by
  re-earning seconds it already banked.
* Nothing is discarded (rule 12). A clip that fails validation is uploaded to
  `_rejected/` with its reason; a clip that fails synthesis outright has no
  audio to upload, so it gets a metadata row with a "-" path instead.
* Gated repos are deferred, not written off (rule 14). A model whose weights
  this token cannot reach is parked and retried on a later round; only when
  every remaining model is blocked does the run stop and say so.
* Crash-proof (rule i). All progress is in the ledger before it is anywhere
  else, so the recovery path is "run it again" rather than a repair procedure.

The feeding thread and the result callback run concurrently on purpose. Feeding
blocks on the pool's bounded queue and the pool blocks on the uploader's, so
back-pressure propagates all the way from S3 to the corpus reader without any
component needing to know about the others.

Global variables:
    DEFAULT_INSTANCES: instances per model before the smoke test measures one.
    HOURS_CHECK_EVERY: batches between ledger target checks.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional, Sequence

from axory import alerts, diskguard, refspeakers
from axory.config import settings
from axory.ledger import (
    MODEL_BLOCKED,
    MODEL_DONE,
    MODEL_PENDING,
    MODEL_RUNNING,
    MODEL_SKIPPED,
    Ledger,
)
from axory.logging_setup import event, get_logger
from axory.plan import ModelPlan
from axory.runners.base import SynthRequest
from axory.runners.pool import ClipOutcome, ModelPool
from axory.transcripts.pools import PoolReader
from axory.uploader import ClipRecord, Uploader

log = get_logger("axory.generate")

DEFAULT_INSTANCES = 2
HOURS_CHECK_EVERY = 4

# How many distinct reference speakers a cloning model rotates through per
# language. Eight was enough for the 84-model run's per-language slices of a few
# hours; a Hindi-only run gives single models 30-70 hours of one language, where
# eight voices would make the speaker distribution the weakest part of the data.
_REF_CLIPS_PER_LANGUAGE = int(os.getenv("AXORY_REF_CLIPS_PER_LANGUAGE", "8"))
_FEED_BATCH_TIMEOUT_SEC = 1800.0
_NO_PROGRESS_GRACE = 3       # consecutive empty slices before giving up on a model


@dataclass
class ModelOutcome:
    """What one model's run produced, for the run report."""

    slug: str
    name: str
    status: str
    hours_done: float = 0.0
    target_hours: float = 0.0
    clips_ok: int = 0
    clips_rejected: int = 0
    clips_failed: int = 0
    instances: int = 0
    batch_size: int = 0
    languages: list[str] = field(default_factory=list)
    skipped_languages: dict[str, str] = field(default_factory=dict)
    reason: str = ""
    seconds: float = 0.0

    def line(self) -> str:
        return (
            f"{self.slug:<32} {self.status:<8} "
            f"{self.hours_done:6.2f}/{self.target_hours:<6.1f}h "
            f"ok={self.clips_ok} rej={self.clips_rejected} fail={self.clips_failed} "
            f"x{self.instances}i/b{self.batch_size}"
            + (f"  [{self.reason}]" if self.reason else "")
        )


@dataclass
class _ClipContext:
    """What the result callback needs that the worker does not send back."""

    language: str
    register: str
    text: str
    words: int
    reference_speaker: str
    filename: str


class ModelRunner:
    """Runs one model to its target hours, or until it cannot continue."""

    def __init__(
        self,
        plan: ModelPlan,
        entry: dict,
        *,
        ledger: Ledger,
        uploader: Uploader,
        guard: Optional[diskguard.DiskGuard] = None,
        instances: int = 0,
        batch_size: int = 0,
        max_clips: int = 0,
        gpus: Sequence[int] = (),
        sample_from_start: bool = False,
        clips_per_language: int = 0,
        language: str = "",
        target_hours: float = 0.0,
    ) -> None:
        self.plan = plan
        self.entry = entry
        self.ledger = ledger
        self.uploader = uploader
        self.guard = guard
        self.max_clips = max_clips
        # Smoke mode again. Slices are ordered language-major, so a plain clip
        # cap takes every clip from the first language and a multilingual model
        # is signed off on English alone. This spreads the same budget over the
        # plan's languages instead: N clips each, then move on. Zero keeps the
        # old behaviour, which is what the real run wants — there the cap is
        # hours, and taking languages in order is deliberate.
        self.clips_per_language = clips_per_language
        # Smoke mode. The plan hands each model a word range far into its pool —
        # model 60 might start at word 8,000,000 — which is correct for the real
        # run but finds nothing in the small pools a smoke test builds. Reading
        # from offset zero instead lets every model be exercised against real
        # text, at the cost of models sharing utterances; the production cursor
        # is left untouched so the real run still allocates as planned.
        self.sample_from_start = sample_from_start
        # Run one language of the plan rather than all of them, which is how the
        # operator asked for the first production pass: English everywhere
        # first, the other 39 languages after. Empty means the whole plan.
        #
        # It scopes accounting as well as feeding. `seconds_done` takes a
        # language, so a pass restricted to English measures its target against
        # English audio only — otherwise the seconds a model already banked in
        # ja or zh (the smoke pass put a few in the bucket for 37 languages)
        # would count towards an English target and quietly under-deliver.
        self.language = (language or "").strip().lower()
        self.gpus = list(gpus) or list(range(settings.gpu_count))

        probe = ledger.probe(plan.slug)
        self.instances = instances or (int(probe["instances"]) if probe else DEFAULT_INSTANCES)
        self.batch_size = batch_size or (int(probe["batch_size"]) if probe else 1)

        self.supports_cloning = str(entry.get("voice", "")).lower() == "clone"
        # Prompt-continuation cloners need the reference clip's text as well as
        # its audio; see `axory.refspeakers`. Only meaningful for a cloner, so
        # it is anded rather than trusted on its own — a catalog row that says
        # `voice="preset"` and `needs_ref_text=True` is a typo, and reading it
        # literally would narrow that model to transcribed languages for a
        # reference it never asks for.
        self.needs_ref_text = self.supports_cloning and bool(
            entry.get("needs_ref_text", False)
        )
        # Built-in voices to rotate through when the model does not clone. The
        # catalog carries `voices` as {language: [names]} (or one flat list for
        # every language); without it every clip from a preset model would be
        # its one default speaker, however many voices the model ships.
        self.voices = entry.get("voices") or {}
        self.architecture = str(entry.get("engine", "") or "unknown")
        self.repo_id = str(entry.get("repo_id", ""))

        # What this pass is asked for, which is not always the plan's own
        # figure. An English-first pass runs each model to its English share of
        # a smaller total; zero means "whatever the plan says", the ordinary
        # case. The plan's `target_hours` is left alone — it is the operator's
        # strict figure and the ledger keeps recording it, so a later pass
        # picks up against the full number rather than against this slice of it.
        self.target_hours = float(target_hours) or plan.target_hours

        self._contexts: dict[str, _ClipContext] = {}
        self._lock = threading.Lock()
        self._refs: dict[str, list[refspeakers.ReferenceClip]] = {}
        self.outcome = ModelOutcome(
            slug=plan.slug, name=plan.name, status=MODEL_PENDING,
            target_hours=self.target_hours, instances=self.instances,
            batch_size=self.batch_size,
        )
        self._stop = threading.Event()
        self._planned = 0
        # Set when the target rule — not a failure — ended the run. A model that
        # was already at target produces no clips this pass, and reporting that
        # as "skipped" alongside the genuinely broken models would be a lie.
        self._hit_target = False
        # Banked seconds are primed from the ledger and then kept in memory so
        # the stop-on-target check can run on every batch rather than every
        # fourth one; a fast model can overshoot badly in four batches.
        self._banked_sec = ledger.seconds_done(plan.slug, self.language)
        self._target_sec = self.target_hours * 3600.0

    @property
    def run_languages(self) -> list[str]:
        """The plan's languages this pass will actually touch."""
        if not self.language:
            return list(self.plan.languages)
        return [self.language] if self.language in self.plan.languages else []

    # -- reference speakers -------------------------------------------------

    def _references(self, language: str) -> Optional[list[refspeakers.ReferenceClip]]:
        """Reference clips for a language, or None if this pair must be skipped.

        Only cloning models need these. When a cloning model has no reference
        audio for a language anywhere in the MLAAD bucket, the operator's rule is
        to skip that (model, language) pair and report it — generating with a
        random other-language voice would put mislabelled data in the dataset.
        """
        if not self.supports_cloning:
            return []
        if language in self._refs:
            return self._refs[language] or None
        clips = refspeakers.fetch(
            language, _REF_CLIPS_PER_LANGUAGE, seed=f"{self.plan.slug}:{language}",
            require_transcript=self.needs_ref_text,
        )
        self._refs[language] = clips
        if not clips:
            reason = (
                "no reference speaker audio with a known transcript for this "
                "language, which this model needs to clone"
                if self.needs_ref_text
                else "no reference speaker audio for this language"
            )
            self.outcome.skipped_languages[language] = reason
            self.ledger.record_skip("model_language", f"{self.plan.slug}/{language}", reason)
            log.warning("%s: skipping %s — %s", self.plan.slug, language, reason)
            return None
        log.info(
            "%s: %d reference clip(s) for %s (tiers: %s)",
            self.plan.slug, len(clips), language,
            ",".join(sorted({c.tier for c in clips})),
        )
        return clips

    # -- feeding ------------------------------------------------------------

    def _slice_requests(self, slice_) -> Iterator[SynthRequest]:
        """Yield one request per transcript line in a slice, resuming mid-slice."""
        language, register = slice_.language, slice_.register
        references = self._references(language)
        if references is None:
            return

        try:
            reader = PoolReader(language, register)
        except FileNotFoundError:
            reason = f"no corpus pool for {language}/{register}"
            log.error("%s: %s", self.plan.slug, reason)
            self.ledger.mark_slice(self.plan.slug, language, register, "failed", reason)
            return

        if self.sample_from_start:
            start, end = 0, max(1, reader.total_words)
        else:
            start, end = slice_.word_start, slice_.word_end

        slice_id = self.ledger.upsert_slice(
            self.plan.slug, language, register, start, end, slice_.word_count,
        )
        row = self.ledger.query_one(
            "SELECT words_done FROM slices WHERE slice_id=?", (slice_id,)
        )
        done = int(row["words_done"]) if row else 0
        cursor = start + done
        if done:
            log.info(
                "%s: resuming %s/%s at word %d of [%d,%d)",
                self.plan.slug, language, register, cursor, start, end,
            )

        for line in reader.slice_lines(cursor, end):
            if self._stop.is_set():
                return
            seq = self.ledger.next_seq(self.plan.slug, language, register)
            # The run tag keeps a profile's clips out of the names an earlier
            # run already used in the same directory. The Azure SAS cannot
            # delete, so a collision would silently replace someone else's
            # clip with no way back.
            tag = f"{settings.clip_tag}_" if settings.clip_tag else ""
            filename = f"{self.plan.slug}_{language}_{tag}{register}_{seq:06d}.flac"
            speaker = "default"
            ref_path = None
            if references:
                # Rotate deterministically so a resume reuses the same voice for
                # the same sequence number and the metadata stays truthful.
                chosen = references[seq % len(references)]
                speaker, ref_path = chosen.speaker, chosen.path
            else:
                presets = (
                    self.voices.get(language) or self.voices.get("*") or []
                    if isinstance(self.voices, dict) else list(self.voices)
                )
                if presets:
                    speaker = str(presets[seq % len(presets)])

            clip_id = self.ledger.plan_clip(
                model_slug=self.plan.slug, language=language, register=register,
                slice_id=slice_id, seq=seq, text=line.text, word_count=int(line.words),
                source_ref=f"{line.source}#{line.index}", ref_speaker=speaker,
                filename=filename,
            )
            if not self.sample_from_start:
                # `words_done` is the production cursor. A smoke run must not
                # move it: the range it read from is not the range the real run
                # will be given, so a non-zero cursor would make production
                # resume past text nothing has actually spoken.
                self.ledger.advance_words(
                    self.plan.slug, language, register, int(line.words)
                )
            if clip_id is None:
                continue  # this exact text was already spoken by this model

            with self._lock:
                self._contexts[clip_id] = _ClipContext(
                    language=language, register=register, text=line.text,
                    words=int(line.words), reference_speaker=speaker, filename=filename,
                )
            self._planned += 1
            yield SynthRequest(
                clip_id=clip_id, text=line.text, language=language, seq=seq,
                ref_audio=ref_path, speaker=speaker,
                seed=abs(hash(clip_id)) % (2**31),
            )

    def _feed(self, pool: ModelPool) -> None:
        """Push every slice's requests into the pool, honouring the stop rules."""
        batch: list[SynthRequest] = []
        batches = 0
        empty_slices = 0
        per_language: dict[str, int] = {}

        for slice_ in self.plan.slices:
            if self._stop.is_set():
                break
            if self.language and slice_.language != self.language:
                continue
            if (self.clips_per_language
                    and per_language.get(slice_.language, 0) >= self.clips_per_language):
                continue
            produced = 0
            for request in self._slice_requests(slice_):
                batch.append(request)
                produced += 1
                per_language[slice_.language] = per_language.get(slice_.language, 0) + 1
                filled = (self.clips_per_language
                          and per_language[slice_.language] >= self.clips_per_language)
                # The cap counts clips *planned*, and the line above has just
                # planned this one, so the batch in hand is already the last one
                # the cap allows. Leaving this to the next `_gate` call meant the
                # cap was noticed only once the following batch had been built,
                # and that batch was then dropped on the floor: a smoke run whose
                # cap equalled the batch size — one instance at batch 1, or Maya1
                # at batch 4 — planned its clips, discarded them and reported
                # "produced no clips" for a model that works.
                capped = bool(self.max_clips) and self._planned >= self.max_clips
                if len(batch) < pool.batch_size and not capped:
                    # A part-filled batch at a language boundary is carried into
                    # the next language rather than flushed short, which is the
                    # honest test: production batches straddle boundaries too,
                    # and a recipe that mishandles a mixed batch should fail here.
                    if filled:
                        break
                    continue

                if not self._gate(pool, batches):
                    batch = []
                    return
                pool.submit(batch, timeout=_FEED_BATCH_TIMEOUT_SEC)
                batch = []
                batches += 1
                if capped:
                    log.info("%s: reached the %d-clip cap for this run",
                             self.plan.slug, self.max_clips)
                    self._stop.set()
                    return
                if filled:
                    break

            if produced == 0:
                empty_slices += 1
                if empty_slices >= _NO_PROGRESS_GRACE and self._planned == 0:
                    log.error(
                        "%s: %d slices in a row produced no text; abandoning",
                        self.plan.slug, empty_slices,
                    )
                    self.outcome.reason = "no usable transcript text"
                    return
            else:
                empty_slices = 0
                if not self.sample_from_start:
                    # A smoke run stops on a clip cap, not on exhausting the
                    # slice; calling it done would make the real run skip it.
                    self.ledger.mark_slice(
                        self.plan.slug, slice_.language, slice_.register, "done"
                    )

        if batch and not self._stop.is_set() and self._gate(pool, batches):
            pool.submit(batch, timeout=_FEED_BATCH_TIMEOUT_SEC)

    def _gate(self, pool: ModelPool, batches: int) -> bool:
        """Checks that run between batches. False means stop feeding.

        The clip cap is deliberately *not* one of them. It is a property of the
        batch already assembled rather than of the run so far, so `_feed` tests
        it there and still submits — a gate that returns False here throws the
        pending batch away, which is exactly the wrong answer for a cap.
        """
        if self._target_sec > 0 and self._projected_seconds() >= self._target_sec:
            log.info(
                "%s: target of %.2f h%s reached (%.2f h banked, %d clips in "
                "flight); stopping",
                self.plan.slug, self.target_hours,
                f" for {self.language}" if self.language else "",
                self._banked_sec / 3600.0, len(self._contexts),
            )
            self._hit_target = True
            self._stop.set()
            return False

        if batches and batches % HOURS_CHECK_EVERY == 0:
            # Reconcile against the ledger periodically: the in-memory counter is
            # per-run, and a resumed run must not re-earn what it already banked.
            self._banked_sec = max(
                self._banked_sec,
                self.ledger.seconds_done(self.plan.slug, self.language),
            )

        if pool.healthy_instances == 0:
            log.error("%s: every instance is down; abandoning the model", self.plan.slug)
            self.outcome.reason = "all model instances died"
            self._stop.set()
            return False

        if self.guard is not None and not self.guard.wait_for_space():
            log.error("%s: no disk space available after waiting; stopping", self.plan.slug)
            self.outcome.reason = "out of disk space"
            self._stop.set()
            return False
        return True

    def _projected_seconds(self) -> float:
        """Banked audio plus a fair estimate of what is still in the pipe.

        Without the in-flight term the feeder keeps queueing work while the
        first results are still being encoded, and a fast model sails past its
        target by however deep the queues are.
        """
        with self._lock:
            in_flight = len(self._contexts)
            produced = self.outcome.clips_ok
            seconds = self.outcome.seconds
        mean = (seconds / produced) if produced else settings.target_clip_sec
        return self._banked_sec + in_flight * mean

    # -- results ------------------------------------------------------------

    def _on_result(self, outcome: ClipOutcome) -> None:
        with self._lock:
            context = self._contexts.pop(outcome.clip_id, None)
        if context is None:
            log.error("result for unknown clip %s — dropping", outcome.clip_id)
            return

        record = ClipRecord(
            clip_id=outcome.clip_id,
            model_slug=self.plan.slug,
            model_name=self.plan.name,
            architecture=self.architecture,
            language=context.language,
            filename=context.filename if outcome.path else "",
            local_path=outcome.path or settings.staging_dir / context.filename,
            duration_sec=outcome.duration_sec,
            transcript=context.text,
            reference_speaker=context.reference_speaker,
            original_file=f"{self.plan.slug}/{context.register}",
            training_data=f"['{self.repo_id}']" if self.repo_id else "['unknown']",
        )

        if outcome.ok:
            self.ledger.mark_generated(
                outcome.clip_id, str(outcome.path), outcome.duration_sec, outcome.sample_rate
            )
            self.ledger.mark_validated(outcome.clip_id)
            with self._lock:
                self.outcome.clips_ok += 1
                self.outcome.seconds += outcome.duration_sec
                self._banked_sec += outcome.duration_sec
            self.uploader.submit(record)
            return

        record.reject_reason = outcome.reason or "unknown"
        record.reject_detail = outcome.detail[:400]
        if outcome.path is not None and outcome.path.is_file():
            # Validation failed but the audio exists: it goes to `_rejected/`
            # with its reason rather than being thrown away.
            self.ledger.mark_generated(
                outcome.clip_id, str(outcome.path), outcome.duration_sec, outcome.sample_rate
            )
            with self._lock:
                self.outcome.clips_rejected += 1
            self.uploader.submit(record)
        else:
            self.uploader.record_failure(record)
            with self._lock:
                self.outcome.clips_failed += 1

    # -- run ----------------------------------------------------------------

    def run(self) -> ModelOutcome:
        from axory.runners.registry import make_spec

        self.ledger.upsert_model(
            slug=self.plan.slug, display_name=self.plan.name,
            target_hours=self.plan.target_hours, framework=self.plan.framework,
        )
        languages = self.run_languages
        if not languages:
            # Only reachable with a language filter on: the operator asked for
            # one language and this model's plan does not contain it. Not a
            # failure, and not something to record against the model either.
            reason = f"{self.language} is not in this model's plan"
            log.info("%s: %s; nothing to do", self.plan.slug, reason)
            self.outcome.status = MODEL_SKIPPED
            self.outcome.reason = reason
            return self.outcome

        already = self.ledger.hours_done(self.plan.slug, self.language)
        # Against this pass's target, not the ledger's — `target_reached` asks
        # about the plan's full figure across every language, which is the wrong
        # question when the pass is one language of a reduced total.
        if self._target_sec > 0 and already * 3600.0 >= self._target_sec:
            log.info("%s already at %.2f h%s; nothing to do", self.plan.slug,
                     already, f" for {self.language}" if self.language else "")
            self.outcome.status = MODEL_DONE
            self.outcome.hours_done = already
            return self.outcome
        if already:
            log.info("%s resuming at %.2f / %.1f h%s", self.plan.slug, already,
                     self.target_hours,
                     f" for {self.language}" if self.language else "")

        for language in languages:
            for rejected in (False, True):
                self.uploader.metadata.load_existing(language, self.plan.slug, rejected)

        accel = self.entry.get("accel")
        spec = make_spec(
            name=self.plan.name, repo_id=self.repo_id, framework=self.plan.framework,
            staging_dir=str(settings.staging_dir), supports_cloning=self.supports_cloning,
            # Omitting this defaulted it to False in the worker, and the worker is
            # where the solver's load-time probe picks its own reference clip. A
            # prompt-continuation cloner then probed with an untranscribed clip,
            # raised, and was recorded as unresolvable — even though `_references`
            # here was about to hand generation the transcribed clips it needs.
            # That took out eleven models in the 84-model smoke: MaskGCT, ZipVoice,
            # LEMAS, SoulX, SoulX-Podcast, LuxTTS, VALL-E X, SILMA, GLM-TTS,
            # Step-Audio-TTS and Step-Audio-EditX, all of which probe fine.
            needs_ref_text=self.needs_ref_text,
            language_hint="per-request",
            engine=str(self.entry.get("force_engine", "")),
            extra={"accel": accel} if accel else None,
        )
        # Instances share a card, so each may only claim its share of it.
        spec["gpu_fraction"] = round(
            min(0.90, 0.90 / max(1, self.instances / max(1, len(self.gpus)))), 3
        )
        # Per-model escape hatch from the catalog, for the handful of repos that
        # need a specific knob (eager mode, a fixed voice, a shorter context).
        spec.update(self.entry.get("spec_overrides") or {})

        self.ledger.set_model_status(self.plan.slug, MODEL_RUNNING)
        started = time.time()
        pool = ModelPool(
            spec, instances=self.instances, batch_size=self.batch_size,
            gpus=self.gpus, on_result=self._on_result,
        )

        try:
            pool.start()
        except Exception as exc:
            return self._load_failed(exc)

        try:
            self._feed(pool)
            pool.drain()
        finally:
            pool.close()
            self.uploader.drain()

        self.outcome.hours_done = self.ledger.hours_done(
            self.plan.slug, self.language
        )
        self.outcome.languages = [
            lang for lang in languages
            if lang not in self.outcome.skipped_languages
        ]
        if self.outcome.reason:
            self.outcome.status = MODEL_BLOCKED
        elif (
            self.outcome.hours_done * 3600.0 >= self._target_sec
            or self.outcome.clips_ok
            or self._hit_target
        ):
            self.outcome.status = MODEL_DONE
        else:
            self.outcome.status = MODEL_SKIPPED
            self.outcome.reason = self.outcome.reason or "produced no clips"
        self.ledger.set_model_status(self.plan.slug, self.outcome.status, self.outcome.reason)

        log.info(
            "%s finished in %.1f min: %s",
            self.plan.slug, (time.time() - started) / 60.0, self.outcome.line(),
        )
        event("model.finished", slug=self.plan.slug, status=self.outcome.status,
              hours=round(self.outcome.hours_done, 3), clips_ok=self.outcome.clips_ok,
              clips_rejected=self.outcome.clips_rejected,
              clips_failed=self.outcome.clips_failed, reason=self.outcome.reason)
        return self.outcome

    def _load_failed(self, exc: Exception) -> ModelOutcome:
        from axory.runners.base import GatedRepoError

        detail = f"{type(exc).__name__}: {exc}"[:400]
        if isinstance(exc, GatedRepoError) or "gated" in detail.lower():
            # Rule 14: park it, do not write it off — access may be granted later.
            self.outcome.status = MODEL_BLOCKED
            self.outcome.reason = f"gated: {detail}"
            self.ledger.set_model_status(self.plan.slug, MODEL_BLOCKED, self.outcome.reason)
            log.warning("%s is gated for this token; deferring", self.plan.slug)
        else:
            self.outcome.status = MODEL_SKIPPED
            self.outcome.reason = f"load failed: {detail}"
            self.ledger.set_model_status(self.plan.slug, MODEL_SKIPPED, self.outcome.reason)
            log.error("%s could not be loaded: %s", self.plan.slug, detail)
        event("model.unavailable", slug=self.plan.slug,
              status=self.outcome.status, reason=self.outcome.reason)
        return self.outcome


def run_models(
    plans: Sequence[ModelPlan],
    catalog: dict[str, dict],
    *,
    ledger: Ledger,
    uploader: Uploader,
    guard: Optional[diskguard.DiskGuard] = None,
    instances: int = 0,
    batch_size: int = 0,
    max_clips: int = 0,
    retry_blocked: bool = True,
    language: str = "",
    targets: Optional[dict[str, float]] = None,
) -> list[ModelOutcome]:
    """Run every plan, retrying gated models once the reachable ones are done.

    The retry round exists because access to a gated repo is granted while the
    run is in flight: the operator asked that generation continue rather than
    require a restart. A model still gated on the second pass is reported, not
    retried forever.
    """
    outcomes: list[ModelOutcome] = []
    blocked: list[ModelPlan] = []

    for index, plan in enumerate(plans, start=1):
        entry = catalog.get(plan.slug)
        if entry is None or entry.get("status") != "ok":
            reason = (entry or {}).get("reason") or "no resolvable model source"
            log.warning("%s: %s — skipping", plan.slug, reason)
            ledger.upsert_model(
                slug=plan.slug, display_name=plan.name,
                target_hours=plan.target_hours, framework=plan.framework,
            )
            ledger.set_model_status(plan.slug, MODEL_SKIPPED, reason)
            outcomes.append(ModelOutcome(
                slug=plan.slug, name=plan.name, status=MODEL_SKIPPED,
                target_hours=plan.target_hours, reason=reason,
            ))
            continue

        log.info(
            "=== [%d/%d] %s (%s, %s, target %.1f h) ===",
            index, len(plans), plan.slug, entry.get("repo_id"),
            plan.framework, plan.target_hours,
        )
        if guard is not None:
            # The guard runs on its own timer and asks what is in use, so it is
            # handed closures over this model's repo and languages rather than a
            # snapshot that would go stale the moment the next model starts.
            repos = frozenset({entry.get("repo_id", "")})
            languages = frozenset([language] if language else plan.languages)
            guard.active_repos = lambda: set(repos)
            guard.active_languages = lambda: set(languages)
            guard.sweep()

        runner = ModelRunner(
            plan, entry, ledger=ledger, uploader=uploader, guard=guard,
            instances=instances, batch_size=batch_size, max_clips=max_clips,
            language=language, target_hours=(targets or {}).get(plan.slug, 0.0),
        )
        outcome = runner.run()
        outcomes.append(outcome)
        if outcome.status == MODEL_BLOCKED and outcome.reason.startswith("gated"):
            blocked.append(plan)

        # The weights are dead to us the moment the model is done; on a 242 GB
        # disk holding them "just in case" is what makes the next model fail.
        diskguard.evict_model_weights(plan.slug, [entry.get("repo_id", "")])

    if retry_blocked and blocked:
        log.info("retrying %d gated model(s) in case access was granted", len(blocked))
        for plan in blocked:
            entry = catalog[plan.slug]
            runner = ModelRunner(
                plan, entry, ledger=ledger, uploader=uploader, guard=guard,
                instances=instances, batch_size=batch_size, max_clips=max_clips,
                language=language,
                target_hours=(targets or {}).get(plan.slug, 0.0),
            )
            retry = runner.run()
            for position, existing in enumerate(outcomes):
                if existing.slug == plan.slug:
                    outcomes[position] = retry
                    break
            diskguard.evict_model_weights(plan.slug, [entry.get("repo_id", "")])

    still_blocked = [o for o in outcomes if o.status == MODEL_BLOCKED]
    if still_blocked and len(still_blocked) == len([o for o in outcomes if o.clips_ok == 0]):
        alerts.alert(
            "Generation stalled",
            f"{len(still_blocked)} model(s) blocked and none produced clips: "
            + ", ".join(o.slug for o in still_blocked[:10]),
            priority="high",
        )
    return outcomes


def report(outcomes: Sequence[ModelOutcome]) -> str:
    """A plain-text summary of a run, for the terminal and the log."""
    lines = [
        f"{'model':<32} {'status':<8} {'hours':<14} counts",
        "-" * 96,
    ]
    lines += [outcome.line() for outcome in outcomes]
    total_hours = sum(o.hours_done for o in outcomes)
    target = sum(o.target_hours for o in outcomes)
    by_status: dict[str, int] = {}
    for outcome in outcomes:
        by_status[outcome.status] = by_status.get(outcome.status, 0) + 1
    lines += [
        "-" * 96,
        f"{len(outcomes)} models: "
        + ", ".join(f"{count} {status}" for status, count in sorted(by_status.items())),
        f"{total_hours:.2f} of {target:.1f} target audio-hours",
        f"clips: {sum(o.clips_ok for o in outcomes)} ok, "
        f"{sum(o.clips_rejected for o in outcomes)} rejected, "
        f"{sum(o.clips_failed for o in outcomes)} failed",
    ]
    skipped_pairs = {
        f"{o.slug}/{lang}": why
        for o in outcomes for lang, why in o.skipped_languages.items()
    }
    if skipped_pairs:
        lines.append(f"skipped (model, language) pairs: {len(skipped_pairs)}")
    return "\n".join(lines)
