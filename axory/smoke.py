"""Measure how far each model parallelises, then prove it end to end.

The operator asked two things of the smoke test, and they are different
questions. First: how many copies of a model can run at once before throughput
stops improving — "even 10 instances of the same small model ... if only it
doesnt degrade throughput". Second: does every one of the 84 models actually
produce a clip that lands in S3.

The first is an experiment and has to be measured rather than guessed. A 100 MB
VITS model and a 15 GB codec-LM behave nothing alike on the same card, and the
ceiling is usually not VRAM but kernel contention, which no static rule
predicts. `discover` doubles the instance count while the measured throughput
keeps improving by a real margin, and stops at the first configuration that does
not — recording the whole ladder, so the decision can be audited later instead
of taken on trust.

The second is a proof and has to touch every layer: real weights, real
transcript, real validation, a real object in the bucket. A model that loads but
writes nothing has not passed.

Throughput is measured in audio-seconds produced per wall-second, not clips per
second. Clips-per-second rewards a model for generating short clips, which is
exactly the wrong incentive when the deliverable is measured in hours.

Global variables:
    INSTANCE_LADDER: candidate instance counts, tried in order.
    IMPROVEMENT_THRESHOLD: relative gain that justifies doubling again.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence

from axory import diskguard
from axory.config import settings
from axory.ledger import Ledger
from axory.logging_setup import event, get_logger
from axory.plan import ModelPlan
from axory.runners.base import SynthRequest
from axory.runners.pool import ModelPool
from axory.runners.registry import make_spec

log = get_logger("axory.smoke")

# Extends past 16 for the small models: TinyTTS was still gaining 22% between
# its last two rungs, so the old ceiling was measuring the ladder rather than
# the model. Nothing large climbs this far — `discover` derives a VRAM ceiling
# from the first rung, and stops anyway once a rung gains less than the
# threshold — so the extra rungs are only ever paid by models that earn them.
INSTANCE_LADDER = (1, 2, 4, 8, 12, 16, 24, 32, 48)
IMPROVEMENT_THRESHOLD = 0.15    # below this, another instance is not worth the VRAM
# Only climbed by backends that batch for real; see `discover`. 32 is the top
# rung because MOSS-TTSD — the largest single block of hours in the run — was
# still gaining at 16 (RTF 5.7 at batch 1, 40.6 at 16, 45.7 at 32), and the
# threshold stops the climb on its own when a model has had enough.
BATCH_LADDER = (1, 4, 16, 32)

# Fraction of installed VRAM the ladder will plan to occupy. The rest absorbs
# the fragmentation and transient peaks that a steady-state measurement of one
# loaded copy does not show.
_VRAM_HEADROOM = 0.85

_PROBE_CLIPS_PER_INSTANCE = 3

# One sentence per language, each around a dozen words — the operator's target
# is a five-second average and an eleven-second ceiling, and at 150 wpm a dozen
# words lands near five. The previous single English probe was twenty-four
# words, which is nine and a half seconds of nominal speech and more than that
# for anything slower than nominal: Irodori-TTS had every probe clip rejected
# `too_long` at 13.62 s, so the model was recorded as failed for producing more
# audio than asked, not for producing bad audio.
#
# The language matters as much as the length. Irodori-TTS is Japanese-only and
# its recipe refuses any other language outright; handing it an English pangram
# measured nothing. These are probe strings, not corpus text — generation draws
# real sentences from the pools — so they only need to be idiomatic enough that
# a front end does not choke on them.
_PROBE_TEXTS = {
    "en": "The sun sets behind the distant hills and the river runs quietly "
          "through the valley.",
    "ja": "夕日が遠くの丘の向こうに沈み、川は静かに谷を流れていきます。",
    "zh": "夕阳落在远处的山丘后面，河水静静地流过山谷。",
    "hi": "सूरज दूर की पहाड़ियों के पीछे ढल रहा है और नदी घाटी में बहती है।",
    "te": "సూర్యుడు దూరపు కొండల వెనుక అస్తమిస్తున్నాడు, నది లోయలో నిశ్శబ్దంగా ప్రవహిస్తోంది.",
    "ta": "சூரியன் தொலைவில் உள்ள மலைகளுக்குப் பின்னால் மறைகிறது, ஆறு பள்ளத்தாக்கில் அமைதியாக ஓடுகிறது.",
    "ar": "تغرب الشمس خلف التلال البعيدة ويجري النهر بهدوء عبر الوادي.",
    "de": "Die Sonne geht hinter den fernen Hügeln unter und der Fluss "
          "fließt ruhig durch das Tal.",
    "es": "El sol se pone tras las colinas lejanas y el río corre "
          "tranquilo por el valle.",
    "fr": "Le soleil se couche derrière les collines lointaines et la "
          "rivière coule tranquillement dans la vallée.",
    "pt": "O sol se põe atrás das colinas distantes e o rio corre "
          "tranquilo pelo vale.",
    "it": "Il sole tramonta dietro le colline lontane e il fiume scorre "
          "tranquillo nella valle.",
    "ru": "Солнце садится за далёкими холмами, и река тихо течёт по долине.",
    "ko": "해가 먼 언덕 너머로 지고 강물은 계곡을 조용히 흘러갑니다.",
    "vi": "Mặt trời lặn sau những ngọn đồi xa và dòng sông chảy lặng lẽ qua thung lũng.",
    "id": "Matahari terbenam di balik bukit yang jauh dan sungai mengalir "
          "tenang melewati lembah.",
    "nl": "De zon gaat onder achter de verre heuvels en de rivier stroomt "
          "rustig door het dal.",
    "pl": "Słońce zachodzi za dalekimi wzgórzami, a rzeka płynie spokojnie doliną.",
    "tr": "Güneş uzaktaki tepelerin ardında batıyor ve nehir vadiden "
          "sessizce akıyor.",
}
REPORT_PATH = settings.config_dir / "smoke_report.json"


def probe_text(language: str) -> str:
    """The probe sentence for a language, English when there is no entry.

    Falling back is right rather than fatal: a model whose language has no
    probe string is still worth measuring, and the English sentence is a fair
    throughput test for anything multilingual. It is only wrong for a
    single-language model that is not English, and that case gets a warning
    here so the eventual `failed` line in the report is readable.
    """
    text = _PROBE_TEXTS.get((language or "en").lower())
    if text is None:
        log.warning("no probe sentence for %s; probing in English", language)
        return _PROBE_TEXTS["en"]
    return text


@dataclass
class Measurement:
    """One (instances, batch) configuration, measured."""

    instances: int
    batch_size: int
    clips_ok: int
    clips_failed: int
    audio_seconds: float
    wall_seconds: float
    load_seconds: float
    vram_mb: int = 0
    error: str = ""
    # Why the failed clips failed, deduplicated. Without this a model whose
    # every clip is rejected reports "0 ok / 2 failed" and nothing else, and
    # the reason has to be reconstructed from the worker's stderr — which is
    # how a StyleTTS2 recipe that synthesised a 440 Hz sine wave (caught by
    # `audio.REJECT_MONOTONE`, so the guard worked) took a whole pass to
    # diagnose.
    failures: tuple[str, ...] = ()
    # Which solver tier actually loaded the model (cached_recipe, pipeline,
    # auto, isolated_env, …). Recorded because "it works" and "it works because
    # someone wrote a recipe for it" need different follow-up.
    kind: str = ""
    # Whether the loaded backend feeds N texts through the model in one call.
    # False means a "batch" is a Python loop, which is why `discover` does not
    # bother climbing the batch ladder for it. Reported per measurement so the
    # saved report shows which models got real batching, not just which recipes
    # were meant to.
    supports_batch: bool = False
    max_batch: int = 0

    @property
    def rtf(self) -> float:
        """Audio-seconds per wall-second, excluding load."""
        return self.audio_seconds / max(1e-6, self.wall_seconds)

    def line(self) -> str:
        if self.error:
            return f"  x{self.instances:<3} b{self.batch_size:<3} FAILED: {self.error[:80]}"
        line = (
            f"  x{self.instances:<3} b{self.batch_size:<3} "
            f"RTF {self.rtf:7.2f}  ok={self.clips_ok} fail={self.clips_failed} "
            f"load={self.load_seconds:.0f}s"
        )
        if self.failures:
            line += "  [" + "; ".join(self.failures)[:120] + "]"
        return line


@dataclass
class ModelProbe:
    """The full ladder for one model, plus the configuration it settled on."""

    slug: str
    name: str
    repo_id: str
    framework: str
    accelerated: bool = False
    accel_reason: str = ""
    measurements: list[Measurement] = field(default_factory=list)
    best_instances: int = 1
    best_batch: int = 1
    best_rtf: float = 0.0
    status: str = "pending"
    reason: str = ""
    # A sample of keys for the report, and the true count. The sample is capped
    # so a report covering 84 models does not carry thousands of keys.
    uploaded_keys: list[str] = field(default_factory=list)
    uploaded_count: int = 0

    def line(self) -> str:
        head = (
            f"{self.slug:<32} {self.status:<9} "
            f"best x{self.best_instances}/b{self.best_batch} RTF {self.best_rtf:6.2f}"
        )
        if self.reason:
            head += f"  [{self.reason[:70]}]"
        return head


def _vram_mb() -> int:
    """VRAM in use across every GPU, in megabytes, counting other processes.

    `mem_get_info` and not `memory_reserved`: the workers are separate
    processes, so the coordinator's own caching allocator holds nothing and
    `memory_reserved` reported zero for every model ever measured. What this
    needs is the device-wide figure, which is what the driver's free/total
    tells us.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        used = 0
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            used += total - free
        return int(used / 1e6)
    except Exception:
        return 0


def _vram_total_mb() -> int:
    """Installed VRAM across every GPU, in megabytes; 0 when there is none."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        return int(sum(
            torch.cuda.mem_get_info(i)[1] for i in range(torch.cuda.device_count())
        ) / 1e6)
    except Exception:
        return 0


def _probe_reference(spec: dict, language: str) -> Optional[Path]:
    """A reference clip for the probe, when the model clones voices.

    A zero-shot cloning model is not optional about this. VibeVoice, for one,
    accepts `voice_samples=None` at its processor and then dereferences the
    resulting `None` inside `generate()`; probing it without a reference
    measures nothing but an AttributeError. Since production always hands these
    models a clip from the MLAAD bucket, the probe should too — otherwise the
    thing being timed is not the thing that will run.

    Returns None when the model does not clone, or when the language has no
    reference audio; in the latter case the caller is about to skip that
    (model, language) pair anyway.
    """
    if not spec.get("supports_cloning"):
        return None
    from axory import refspeakers

    try:
        # Default seed on purpose: it picks the same clip generation will, so the
        # probe reuses whatever is already cached rather than pulling another.
        clips = refspeakers.fetch(
            language, 1, require_transcript=bool(spec.get("needs_ref_text")),
        )
    except Exception as exc:  # network or bucket trouble is not a model failure
        log.warning("could not fetch a probe reference for %s: %s", language, exc)
        return None
    if not clips:
        log.warning(
            "%s clones voices but %s has no reference audio; probing without one",
            spec.get("name", "model"), language,
        )
        return None
    log.info("probing %s with reference clip %s",
             spec.get("name", "model"), clips[0].path.name)
    return clips[0].path


def _probe_requests(
    count: int, language: str, reference: Optional[Path] = None
) -> list[SynthRequest]:
    return [
        SynthRequest(
            clip_id=f"__probe__{index:04d}", text=probe_text(language),
            language=language, seq=index, ref_audio=reference,
        )
        for index in range(count)
    ]


def measure(
    spec: dict,
    instances: int,
    batch_size: int,
    *,
    language: str = "en",
    clips: int = 0,
    gpus: Sequence[int] = (),
    load_timeout: float = 0.0,
) -> Measurement:
    """Run one configuration and time it, warmup excluded.

    The pool is created and destroyed inside the measurement so each rung of the
    ladder starts from a cold allocator; leaving a previous configuration's
    memory arena behind makes later rungs look worse than they are.

    `gpus` restricts which cards the instances land on; `axory resolve` uses it
    to keep model loads off the card hosting the recipe LLM.
    """
    total = clips or instances * _PROBE_CLIPS_PER_INSTANCE
    # Resolved before the pool starts: the first call may download the clip, and
    # that is neither load time nor synthesis time.
    reference = _probe_reference(spec, language)
    outcomes: list = []
    pool = ModelPool(
        spec, instances=instances, batch_size=batch_size, gpus=gpus,
        on_result=outcomes.append,
        **({"load_timeout": load_timeout} if load_timeout else {}),
    )
    load_started = time.time()
    try:
        pool.start()
    except Exception as exc:
        return Measurement(
            instances=instances, batch_size=batch_size, clips_ok=0, clips_failed=0,
            audio_seconds=0.0, wall_seconds=0.0,
            load_seconds=time.time() - load_started,
            error=f"{type(exc).__name__}: {exc}"[:300],
        )
    load_seconds = time.time() - load_started

    try:
        # One throwaway batch per instance first: the first call to a model pays
        # for kernel autotuning and lazy weight materialisation, and charging
        # that to the measurement makes every model look several times slower.
        pool.submit_all(_probe_requests(instances, language, reference))
        pool.drain()
        outcomes.clear()

        started = time.time()
        pool.submit_all(_probe_requests(total, language, reference))
        pool.drain()
        wall = time.time() - started
        vram = _vram_mb()
        loaded_info = next(
            (instance.info for instance in pool.workers if instance.info), {}
        )
        kind = str((loaded_info.get("extra") or {}).get("kind", ""))
        batched = bool(loaded_info.get("supports_batch"))
        max_batch = int(loaded_info.get("max_batch") or 0)
    finally:
        pool.close()

    ok = [o for o in outcomes if o.ok]
    for outcome in outcomes:
        if outcome.path is not None:
            Path(outcome.path).unlink(missing_ok=True)

    # Deduplicated in first-seen order: three instances of the same model fail
    # the same way three times, and repeating it says nothing.
    failures: list[str] = []
    for outcome in outcomes:
        if outcome.ok:
            continue
        note = " ".join(part for part in (outcome.stage, outcome.reason,
                                          outcome.detail) if part).strip()
        if note and note not in failures:
            failures.append(note[:200])
    if failures:
        emit = log.warning if not ok else log.info
        emit("probe x%d b%d: %d/%d clips rejected: %s", instances, batch_size,
             len(outcomes) - len(ok), len(outcomes), " | ".join(failures)[:400])

    return Measurement(
        instances=instances, batch_size=batch_size, clips_ok=len(ok),
        clips_failed=len(outcomes) - len(ok),
        audio_seconds=sum(o.duration_sec for o in ok),
        wall_seconds=wall, load_seconds=load_seconds, vram_mb=vram, kind=kind,
        failures=tuple(failures[:4]),
        supports_batch=batched, max_batch=max_batch,
    )


def discover(
    spec: dict,
    *,
    language: str = "en",
    max_instances: int = 0,
    batch_ladder: Sequence[int] = (),
) -> tuple[list[Measurement], int, int]:
    """Find the (instances, batch) that produces the most audio per second.

    Two ladders, climbed in that order, because they are not independent and the
    order decides which answer you get. Batch first, at one instance: a model
    with a real batch path gets most of its speedup from the batch, and
    measuring instances at batch 1 first would credit that speedup to copies of
    the model instead — settling on sixteen instances of something that would
    have done better as four instances of batch 16, at a quarter of the VRAM.
    Models without a batch path skip the first ladder entirely and this reduces
    to what it was before: climb instances until the gain stops paying.

    Returns (measurements, best_instances, best_batch). Stops early on the first
    configuration that fails outright — a model that cannot run two copies will
    not run four, and each failed rung costs a full model load.
    """
    ceiling = max_instances or settings.max_model_instances
    measurements: list[Measurement] = []
    baseline_vram = _vram_mb()

    # -- rung zero, which every model pays: one copy, one clip at a time -----
    first = measure(spec, 1, 1, language=language)
    measurements.append(first)
    log.info("%s %s", spec.get("name"), first.line())
    if first.error or first.clips_ok == 0:
        return measurements, 1, 1

    best_rtf = first.rtf
    best_instances = 1
    best_batch = 1

    # What one copy costs, measured, decides how many copies may be tried. The
    # ladder used to stop at 16 for everything, which both truncated the small
    # models — TinyTTS was still gaining 22% at its top rung — and left the
    # large ones to discover their limit by running out of memory, at the price
    # of a whole model load per failed rung. A CPU-only model reports no VRAM
    # and keeps the caller's ceiling.
    per_instance = max(0, first.vram_mb - baseline_vram)
    total_vram = _vram_total_mb()
    if per_instance > 0 and total_vram > 0:
        fits = int(total_vram * _VRAM_HEADROOM) // per_instance
        if fits < ceiling:
            log.info(
                "%s: one copy holds %d MB of %d MB; capping the ladder at "
                "%d instance(s)",
                spec.get("name"), per_instance, total_vram, max(1, fits),
            )
            ceiling = max(1, fits)

    # -- ladder one: batch size, at one instance -----------------------------
    if not first.supports_batch:
        log.info("%s: no real batch path; leaving batch size at 1",
                 spec.get("name"))
    else:
        # A recipe that declares MAX_BATCH means it, usually because past that
        # the padding waste or the KV cache stops paying.
        rungs = [
            size for size in (batch_ladder or BATCH_LADDER)
            if size > 1 and (not first.max_batch or size <= first.max_batch)
        ]
        for batch in rungs:
            result = measure(
                spec, 1, batch, language=language, clips=batch * 2,
            )
            measurements.append(result)
            log.info("%s %s", spec.get("name"), result.line())
            if result.error or result.clips_ok == 0:
                break
            if result.rtf <= best_rtf * (1.0 + IMPROVEMENT_THRESHOLD):
                log.info("%s: batch %d did not pay; settling on batch %d",
                         spec.get("name"), batch, best_batch)
                break
            best_rtf, best_batch = result.rtf, batch

    # A batch of sixteen holds sixteen sets of activations and sixteen KV
    # caches, so the ceiling derived from batch 1 above is now wrong — and wrong
    # in the direction that ends in an out-of-memory kill halfway up the second
    # ladder. Re-derived from what the winning batch actually held.
    if best_batch > 1:
        won = next(
            (m for m in reversed(measurements)
             if m.instances == 1 and m.batch_size == best_batch), None
        )
        held = max(0, (won.vram_mb if won else 0) - baseline_vram)
        if held > 0 and total_vram > 0:
            fits = max(1, int(total_vram * _VRAM_HEADROOM) // held)
            if fits < ceiling:
                log.info(
                    "%s: one copy at batch %d holds %d MB; re-capping the "
                    "instance ladder at %d",
                    spec.get("name"), best_batch, held, fits,
                )
                ceiling = fits

    # -- ladder two: instances, at the batch size that won -------------------
    for instances in INSTANCE_LADDER:
        if instances == 1 or instances > ceiling:
            continue
        result = measure(
            spec, instances, best_batch, language=language,
            clips=max(instances * _PROBE_CLIPS_PER_INSTANCE,
                      instances * best_batch),
        )
        measurements.append(result)
        log.info("%s %s", spec.get("name"), result.line())
        if result.error or result.clips_ok == 0:
            break

        gain = (result.rtf - best_rtf) / max(1e-6, best_rtf)
        if result.rtf > best_rtf:
            best_rtf, best_instances = result.rtf, instances
        if gain < IMPROVEMENT_THRESHOLD:
            log.info(
                "%s: %d instances gained only %.0f%%; settling on %d",
                spec.get("name"), instances, gain * 100, best_instances,
            )
            break

    return measurements, best_instances, best_batch


def probe_model(
    plan: ModelPlan,
    entry: dict,
    *,
    ledger: Ledger,
    max_instances: int = 0,
    quick: bool = False,
) -> ModelProbe:
    """Measure one model, and record the winning configuration in the ledger."""
    from axory.runners.accelerated import describe_support

    accel = entry.get("accel")
    spec = make_spec(
        name=plan.name, repo_id=str(entry.get("repo_id", "")),
        framework=plan.framework, staging_dir=str(settings.staging_dir),
        supports_cloning=str(entry.get("voice", "")).lower() == "clone",
        needs_ref_text=bool(entry.get("needs_ref_text", False)),
        language_hint="per-request",
        extra={"accel": accel} if accel else None,
    )
    support = describe_support(spec)
    probe = ModelProbe(
        slug=plan.slug, name=plan.name, repo_id=spec["repo_id"],
        framework=plan.framework, accelerated=support["accelerated"],
        accel_reason=support["reason"],
    )

    language = plan.languages[0] if plan.languages else "en"
    try:
        if quick:
            result = measure(spec, 1, 1, language=language)
            measurements, best_instances, best_batch = [result], 1, 1
        else:
            measurements, best_instances, best_batch = discover(
                spec, language=language, max_instances=max_instances
            )
    except Exception as exc:
        probe.status = "error"
        probe.reason = f"{type(exc).__name__}: {exc}"[:300]
        log.exception("probing %s crashed", plan.slug)
        return probe

    probe.measurements = measurements
    probe.best_instances = best_instances
    probe.best_batch = best_batch
    usable = [m for m in measurements if not m.error and m.clips_ok]
    probe.best_rtf = max((m.rtf for m in usable), default=0.0)

    if not usable:
        probe.status = "failed"
        failures = [m.error for m in measurements if m.error]
        # A repo we have not been granted is not a broken model, and the two
        # want different responses: one needs a fix, the other needs an access
        # request and nothing else. Kept out of the resume pass's terminal set
        # on purpose, so that granting access and re-running picks it up.
        if any("gated" in (f or "").lower() for f in failures):
            probe.status = "gated"
            probe.reason = next(f for f in failures if "gated" in (f or "").lower())
            log.warning("%s: repo is gated for this token; skipping and "
                        "continuing with the rest", plan.slug)
            return probe
        # A model that loaded and then had every clip rejected has no `error`;
        # its reason lives in the per-clip verdicts, and "produced no usable
        # audio" on its own is not enough to act on.
        rejects = [note for m in measurements for note in m.failures]
        probe.reason = (
            failures[0] if failures
            else ("every clip rejected: " + "; ".join(dict.fromkeys(rejects))[:240]
                  if rejects else "produced no usable audio")
        )
        return probe

    probe.status = "ok"
    ledger.save_probe(
        plan.slug, instances=best_instances, batch_size=best_batch,
        rtf=probe.best_rtf, vram_mb=max(m.vram_mb for m in usable),
        notes=json.dumps({"accel": support["reason"],
                          "ladder": [m.instances for m in measurements]}),
    )
    log.info(
        "%s: settled on %d instance(s), batch %d, RTF %.2f",
        plan.slug, best_instances, best_batch, probe.best_rtf,
    )
    event("smoke.probed", slug=plan.slug, instances=best_instances,
          batch=best_batch, rtf=round(probe.best_rtf, 2),
          accelerated=support["accelerated"])
    return probe


def run(
    plans: Sequence[ModelPlan],
    catalog: dict[str, dict],
    *,
    ledger: Ledger,
    max_instances: int = 0,
    quick: bool = False,
    upload: bool = True,
    guard: Optional[diskguard.DiskGuard] = None,
    force: bool = False,
    clips_per_language: int = 0,
    reuse_config: bool = False,
) -> list[ModelProbe]:
    """Probe every model, then generate and upload real clips for each.

    The generation pass uses the ordinary `ModelRunner`, not a special path.
    Testing the smoke path with different code from the production path would
    prove the wrong thing.

    Resumable unless `force`: a model that already probed `ok` and put clips in
    the bucket keeps its row and is not run again. Eighty-four models is many
    hours of ladder-climbing, and losing all of it to a crash at model seventy
    is the difference between a rerun that costs minutes and one that costs a
    night. Anything that failed is retried, on the assumption that the reason
    it failed is what changed between the two invocations.
    """
    from axory import recipes
    from axory.generate import ModelRunner
    from axory.uploader import Uploader

    # Hand-written recipes live in the repo; the solver's cache is disposable
    # and it deletes recipes that fail to import. Put ours back before anything
    # spawns a worker.
    recipes.sync_once()

    def settled(probe: Optional[ModelProbe]) -> bool:
        """Whether a previous probe leaves nothing for this invocation to do.

        Uploading is part of "done" when uploading was asked for: a probe
        recorded by a `--no-upload` run is a valid measurement but has put no
        clips in the bucket, and skipping it on the strength of its status
        would quietly leave a hole in the dataset.
        """
        if probe is None or probe.status != "ok":
            return False
        return bool(probe.uploaded_keys) or not upload

    # Loaded even under `force`, because it serves two purposes: deciding what
    # to skip (which `force` turns off) and carrying rows this invocation is
    # not touching (which it must not). `axory smoke --only TinyTTS` used to
    # replace the whole report with one row, silently discarding six models'
    # worth of measurements and making the next resume redo them.
    existing = load_report()
    targeted = {plan.slug for plan in plans}
    carried = [row for slug, row in existing.items() if slug not in targeted]
    if carried:
        log.info("carrying %d untouched model(s) through into the report",
                 len(carried))

    previous = {} if force else existing
    done = sum(1 for plan in plans if settled(previous.get(plan.slug)))
    if done:
        log.info("%d model(s) already probed in %s; %d to go",
                 done, REPORT_PATH.name, len(plans) - done)

    uploader = Uploader(ledger).start() if upload else None
    probes: list[ModelProbe] = []

    try:
        for index, plan in enumerate(plans, start=1):
            earlier = previous.get(plan.slug)
            if settled(earlier):
                log.info("[%d/%d] %s: already probed at x%d/b%d RTF %.2f; skipping",
                         index, len(plans), plan.slug, earlier.best_instances,
                         earlier.best_batch, earlier.best_rtf)
                probes.append(earlier)
                save_report(probes + carried)
                continue

            entry = catalog.get(plan.slug)
            if entry is None or entry.get("status") != "ok":
                reason = (entry or {}).get("reason") or "no resolvable model source"
                log.warning("[%d/%d] %s: %s", index, len(plans), plan.slug, reason)
                probes.append(ModelProbe(
                    slug=plan.slug, name=plan.name,
                    repo_id=(entry or {}).get("repo_id", ""),
                    framework=plan.framework, status="skipped", reason=reason,
                ))
                continue

            log.info("=== smoke [%d/%d] %s (%s) ===",
                     index, len(plans), plan.slug, entry.get("repo_id"))
            if guard is not None:
                guard.sweep()

            # `existing`, not `previous`: the recorded configuration is still
            # valid under `--force`, which is the combination this exists for.
            # A pass that only wants more languages in the bucket should not
            # spend an hour re-deriving instance counts that did not change,
            # but it does need `--force` to get past the resume skip.
            recorded = existing.get(plan.slug) if reuse_config else None
            if recorded is not None and recorded.status == "ok" and recorded.best_instances:
                log.info("%s: reusing recorded x%d/b%d (RTF %.2f); skipping the ladder",
                         plan.slug, recorded.best_instances, recorded.best_batch,
                         recorded.best_rtf)
                probe = replace(
                    recorded,
                    # This invocation's own upload result, not the last one's.
                    uploaded_count=0, uploaded_keys=[], measurements=[],
                )
            else:
                if reuse_config:
                    log.info("%s: nothing usable recorded; climbing the ladder",
                             plan.slug)
                probe = probe_model(
                    plan, entry, ledger=ledger, max_instances=max_instances, quick=quick
                )

            if probe.status == "ok" and uploader is not None:
                # Rule from the operator: generate as many clips as the instance
                # count we settled on, and put them in the bucket for real.
                clips = max(probe.best_instances, 1) * probe.best_batch
                if clips_per_language:
                    # Every language gets its quota, so the total is the quota
                    # times the languages actually planned for this model.
                    clips = clips_per_language * max(len(plan.languages), 1)
                    log.info("%s: covering %d language(s) at %d clip(s) each",
                             plan.slug, len(plan.languages), clips_per_language)
                runner = ModelRunner(
                    plan, entry, ledger=ledger, uploader=uploader, guard=guard,
                    instances=probe.best_instances, batch_size=probe.best_batch,
                    max_clips=clips, sample_from_start=True,
                    clips_per_language=clips_per_language,
                )
                outcome = runner.run()
                probe.uploaded_count = outcome.clips_ok
                probe.uploaded_keys = [
                    row["s3_key"] for row in ledger.query(
                        "SELECT s3_key FROM clips WHERE model_slug=? AND s3_key IS NOT NULL "
                        "AND s3_key != '' ORDER BY updated_at DESC LIMIT ?",
                        # Enough to list a per-language run in full; the report
                        # is what the operator audits from, and a truncated key
                        # list hides exactly the languages this flag added.
                        (plan.slug, max(20, clips)),
                    )
                ]
                if not probe.uploaded_keys:
                    probe.status = "no-upload"
                    probe.reason = outcome.reason or "no clip reached S3"

            probes.append(probe)
            diskguard.evict_model_weights(plan.slug, [entry.get("repo_id", "")])
            save_report(probes + carried)
    finally:
        if uploader is not None:
            uploader.close()

    save_report(probes + carried)
    return probes


def load_report(path: Optional[Path] = None) -> dict[str, ModelProbe]:
    """Previous probes by slug, so a killed run can pick up where it stopped.

    An unreadable or half-written report is worth nothing and is not worth
    failing over: the cost of ignoring it is re-probing, which is what would
    have happened anyway without a report at all.
    """
    target = path or REPORT_PATH
    if not target.is_file():
        return {}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("ignoring unreadable smoke report %s: %s", target, exc)
        return {}
    known = set(ModelProbe.__dataclass_fields__)
    out: dict[str, ModelProbe] = {}
    for row in payload.get("models", []):
        fields = {k: v for k, v in row.items() if k in known}
        # `measurements` round-trips as dicts; the resume path only reads the
        # scalar verdict off a probe, so rehydrating them buys nothing and
        # would break on any field added to `Measurement` since it was written.
        fields["measurements"] = []
        try:
            out[row["slug"]] = ModelProbe(**fields)
        except (KeyError, TypeError) as exc:
            log.warning("ignoring malformed probe row: %s", exc)
    return out


def save_report(probes: Sequence[ModelProbe], path: Optional[Path] = None) -> Path:
    """Write the report after every model, so a killed run still leaves data."""
    target = path or REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.time(),
        "models": [asdict(probe) for probe in probes],
    }
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def report(probes: Sequence[ModelProbe]) -> str:
    lines = [f"{'model':<32} {'status':<9} configuration", "-" * 96]
    lines += [probe.line() for probe in probes]
    by_status: dict[str, int] = {}
    for probe in probes:
        by_status[probe.status] = by_status.get(probe.status, 0) + 1
    accelerated = [p for p in probes if p.accelerated]
    lines += [
        "-" * 96,
        f"{len(probes)} models: "
        + ", ".join(f"{n} {s}" for s, n in sorted(by_status.items())),
        f"{len(accelerated)} on an accelerated engine "
        f"({len([p for p in probes if p.framework.lower().rstrip('*') != 'none'])} "
        "recommended one by the sheet)",
        (f"{sum(p.uploaded_count or len(p.uploaded_keys) for p in probes)} "
        "clips uploaded to "
        + settings.object_uri(settings.bucket, f"{settings.prefix}/")),
    ]
    return "\n".join(lines)
