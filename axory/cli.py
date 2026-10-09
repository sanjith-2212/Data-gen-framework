"""Terminal entry point: `axory <command>`.

The operator asked for this to be runnable from a terminal and to leave logs
verbose enough to reconstruct a run afterwards, so every command sets up file
logging first and prints a summary at the end rather than only to the log.

The commands are ordered the way a run actually goes:

    axory doctor        # is anything obviously broken?
    axory catalog       # can each of the 84 model sources be reached?
    axory plan          # freeze the word allocation
    axory preflight     # do the transcript sources resolve, per language?
    axory refspeakers   # which languages have reference audio?
    axory refpool       # (Hindi) build a local pool of real reference speakers
    axory pools         # build the transcript corpus
    axory smoke         # measure parallelism, upload a clip per model
    axory run           # the real thing
    axory status        # where did it get to?

`run` and `smoke` are resumable: both derive their starting point from the
ledger, so the recovery procedure after any crash is to run the same command
again.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from axory import alerts, diskguard, refspeakers, s3io
from axory.catalog import accel
from axory.config import settings
from axory.ledger import Ledger
from axory.logging_setup import event, get_logger, setup_logging
from axory.plan import build_plans, load_plan, pool_requirements, save_plan, verify_no_overlap

log = get_logger("axory.cli")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _catalog() -> dict[str, dict]:
    """The resolved model catalog, keyed by slug."""
    path = settings.config_dir / "catalog_resolved.json"
    if not path.is_file():
        raise SystemExit(
            f"no resolved catalog at {path} — run `axory catalog` first"
        )
    entries = json.loads(path.read_text(encoding="utf-8"))
    _warn_on_catalog_drift(entries, path)
    # Hand-verified vLLM/SGLang layouts live in code, not in the resolved
    # catalog, which is regenerated from the Hub and would drop them.
    accel.apply(entries)
    return {entry["slug"]: entry for entry in entries}


def _warn_on_catalog_drift(entries: Sequence[dict], path: Path) -> None:
    """Shout when the frozen catalog predates a field `ResolvedModel` now has.

    The catalog is written once and read by every later command, so a field
    added to the dataclass after the last `axory catalog` run is simply absent
    from the file — and every reader is a `.get()`, which returns `None` and
    reads as "no". That is not hypothetical: `needs_ref_text` was added to
    `ResolvedModel` after the catalog was frozen, so 81 of 84 rows lacked it,
    and `smoke.py` passes `require_transcript=bool(spec.get("needs_ref_text"))`.
    Every cloning model that conditions on the reference *text* was therefore
    handed an untranscribed clip. Three recipes raise on that and were recorded
    as failures; the rest degrade quietly, which would have put hours of
    mumbling into the dataset with nothing in the log to say why.

    A warning rather than a hard exit, because the recovery is one command and
    refusing to run at all would be worse when the missing field is cosmetic.
    """
    from dataclasses import fields as dataclass_fields

    from axory.catalog.resolve import ResolvedModel

    known = [f.name for f in dataclass_fields(ResolvedModel)]
    # Counted per row, not unioned across the file. A partial recheck leaves a
    # handful of rows carrying the new field and the rest without it — which is
    # exactly the state the `needs_ref_text` bug was found in, and a
    # union-of-all-keys test would have called that catalog complete.
    gaps = {
        name: sum(1 for entry in entries if name not in entry)
        for name in known
    }
    gaps = {name: count for name, count in gaps.items() if count}
    if not gaps:
        return
    detail = ", ".join(f"{name} ({count}/{len(entries)} rows)"
                       for name, count in sorted(gaps.items()))
    log.warning(
        "%s predates %d field(s) on ResolvedModel: %s — every reader sees them "
        "as absent, which reads as a falsy default rather than as an error. "
        "Re-run `axory catalog --recheck` before generating.",
        path, len(gaps), detail,
    )


def _plans(only: Sequence[str] = (), limit: int = 0):
    plans = load_plan()
    if not plans:
        raise SystemExit("no frozen plan — run `axory plan` first")
    if only:
        wanted = {name.lower() for name in only}
        plans = [
            p for p in plans
            if p.slug.lower() in wanted or p.name.lower() in wanted
        ]
        if not plans:
            raise SystemExit(f"no plan matched {', '.join(only)}")
    if limit:
        plans = plans[:limit]
    return plans


def _language_pass(plans, language: str, total_hours: float):
    """Narrow a set of plans to one language and a smaller total.

    Returns `(plans, targets)`: the plans that can serve `language` at all, and
    the hours each is asked for this pass. An empty `targets` means "use the
    plan's own figures", which is what an unrestricted run does.

    The split is proportional to what the plan already allocates each model, so
    a reduced pass is a scaled-down version of the plan rather than a different
    plan — the sheet's relative weighting between models is the one part of the
    allocation that is not ours to reinvent.

    Two models are dropped before the split rather than after:

    * one whose plan does not list the language at all. Three rows are
      Japanese- or Indic-only and have no English share to take.
    * one the smoke report could not get working. Its share would be counted
      towards the total and then never produced, so asking for 500 hours would
      quietly deliver 480. Leaving it out means the number asked for is the
      number that can land.
    """
    from axory import smoke

    if language:
        plans = [p for p in plans if language in p.languages]
        if not plans:
            raise SystemExit(f"no planned model serves language {language!r}")
    if total_hours <= 0:
        return plans, {}

    def share(plan) -> float:
        per_language = plan.hours_per_language()
        return per_language.get(language, 0.0) if language else plan.target_hours

    report = smoke.load_report()
    working = [
        p for p in plans
        if share(p) > 0 and getattr(report.get(p.slug), "status", "ok") == "ok"
    ]
    excluded = [p.slug for p in plans if p not in working]
    if not working:
        raise SystemExit("no working model has hours planned for this pass")
    if excluded:
        log.warning(
            "%d model(s) left out of the %.0f-hour split — the smoke report "
            "does not have them working: %s",
            len(excluded), total_hours, ", ".join(sorted(excluded)),
        )

    planned = sum(share(p) for p in working)
    scale = total_hours / planned
    targets = {p.slug: share(p) * scale for p in working}
    log.info(
        "%.0f h over %d model(s) = %.1f%% of the %.0f h the plan allocates "
        "them%s",
        total_hours, len(working), scale * 100.0, planned,
        f" for {language}" if language else "",
    )
    return working, targets


def _guard(uploader=None) -> diskguard.DiskGuard:
    return diskguard.DiskGuard(
        drain=(uploader.drain if uploader is not None else None)
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check every external dependency the run needs, without loading a model."""
    import tempfile

    from axory.runners import selftest
    from axory.runners.pool import ModelPool
    from axory.runners.base import SynthRequest

    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))

    print("axory doctor\n")

    state = diskguard.state()
    record("disk", state.free_gb >= settings.min_free_gb, str(state))

    try:
        gpus, vram = _gpu_info()
        record("gpu", gpus > 0, f"{gpus} device(s), {vram:.0f} GB total")
    except Exception as exc:
        record("gpu", False, str(exc))

    for scope, ok in s3io.check_access().items():
        record(f"s3:{scope}", ok)

    try:
        ledger = Ledger()
        ledger.recover()
        record("ledger", True, str(settings.ledger_path))
        ledger.close()
    except Exception as exc:
        record("ledger", False, str(exc))

    record("hf token", bool(settings.hf_token),
           "set" if settings.hf_token else "missing — gated repos will be skipped")
    record("alerts", bool(settings.telegram_bot_token or settings.ntfy_topic),
           alerts.subscribe_hint())

    # The solver installs a model's own dependencies at load time. A uv-created
    # venv has no pip, so that whole tier fails silently and every model falls
    # through to the expensive LLM-recipe path — worth one subprocess to catch.
    try:
        pip_version = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True, text=True, timeout=60,
        )
        record("pip", pip_version.returncode == 0,
               pip_version.stdout.strip().split(" from ")[0] or
               "missing — run `uv pip install pip`; the solver cannot install "
               "model dependencies without it")
    except Exception as exc:
        record("pip", False, str(exc))

    # Not a hard requirement — the run works without it, ~60% slower — but its
    # absence would otherwise only show up as every model settling on two
    # instances and nobody knowing why.
    from axory import mps

    record("cuda mps", mps.available(),
           "available" if mps.available() else
           f"{mps.CONTROL} not installed; workers sharing a GPU will "
           "time-slice it (measured ~60% slower on Orpheus and Fish S2-Pro)")

    # The allocation sheet asks for vLLM on 16 models and SGLang on 8. Without
    # them those models still generate, just on the generic path at a fraction
    # of the throughput the sheet's hour estimates assume — so this is a real
    # check, not a nicety.
    for package in ("vllm", "sglang"):
        try:
            module = importlib.import_module(package)
            record(package, True, getattr(module, "__version__", "installed"))
        except Exception as exc:
            record(package, False,
                   f"not importable ({type(exc).__name__}); models the sheet "
                   f"assigns to {package} will fall back to the generic path")

    # `axory resolve` needs a working recipe LLM to wire up the ~60 models no
    # generic loader can touch. Report which backend it would use, and whether
    # the local one can actually be hosted.
    try:
        from axory.solver_llm import DEFAULT_MODELS

        import torch

        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / 1e9
            if torch.cuda.is_available() else 0.0
        )
        record("solver llm", vram_gb >= 40.0,
               f"local vLLM ({DEFAULT_MODELS[0]}) on a {vram_gb:.0f} GB GPU"
               if vram_gb >= 40.0 else
               f"only {vram_gb:.0f} GB of VRAM — too small to host the coder "
               "model; set AXORY_SOLVER_LLM_BASE_URL to a remote endpoint")
    except Exception as exc:
        record("solver llm", False, str(exc))

    plans = load_plan()
    record("plan", bool(plans), f"{len(plans)} models" if plans else "not built")
    catalog_path = settings.config_dir / "catalog_resolved.json"
    record("catalog", catalog_path.is_file(), str(catalog_path))

    # The whole subprocess -> validate -> FLAC chain, with a fake model.
    try:
        staging = Path(tempfile.mkdtemp(prefix="axory-doctor-", dir=settings.staging_dir))
        outcomes: list = []
        pool = ModelPool(
            selftest.spec("doctor", str(staging)), instances=2, batch_size=2,
            on_result=outcomes.append,
        )
        pool.start()
        pool.submit_all([
            SynthRequest(clip_id=f"doctor{i}", text=f"self test number {i} of the pipeline",
                         language="en", seq=i)
            for i in range(6)
        ])
        pool.drain()
        pool.close()
        good = sum(1 for o in outcomes if o.ok)
        files = list(staging.glob("*.flac"))
        record("worker pipeline", good == 6 and len(files) == 6,
               f"{good}/6 clips, {len(files)} FLAC files")
        for file in files:
            file.unlink(missing_ok=True)
        staging.rmdir()
    except Exception as exc:
        record("worker pipeline", False, f"{type(exc).__name__}: {exc}")

    failed = [name for name, ok, _ in checks if not ok]
    print()
    if failed:
        print(f"{len(failed)} check(s) failed: {', '.join(failed)}")
        return 1
    print(f"all {len(checks)} checks passed")
    return 0


def _gpu_info() -> tuple[int, float]:
    import torch

    if not torch.cuda.is_available():
        return 0, 0.0
    count = torch.cuda.device_count()
    total = sum(
        torch.cuda.get_device_properties(i).total_memory for i in range(count)
    ) / 1e9
    return count, total


def cmd_catalog(args: argparse.Namespace) -> int:
    from axory.catalog import resolve

    if not args.recheck and resolve.OUTPUT_PATH.is_file():
        resolved = resolve.load_resolved()
        print(f"using the cached catalog at {resolve.OUTPUT_PATH} (--recheck to redo)")
    else:
        resolved = resolve.resolve_all(names=args.only or None)

    ok = [r for r in resolved.values() if r.status == "ok"]
    print(f"{len(ok)}/{len(resolved)} model sources resolved")
    for name, entry in sorted(resolved.items()):
        if entry.status != "ok":
            print(f"  {name:<34} {entry.status}: {entry.reason[:70]}")
    return 0 if ok else 1


def cmd_plan(args: argparse.Namespace) -> int:
    from axory.catalog.resolve import documented_languages
    from axory.plan import load_allocation

    rows = load_allocation()
    plans = build_plans(rows, documented_languages=documented_languages())
    violations = verify_no_overlap(plans)
    if violations:
        print(f"REFUSING TO SAVE: {len(violations)} overlapping word range(s)")
        for violation in violations[:10]:
            print(f"  {violation}")
        return 1

    path = save_plan(plans)
    pools = pool_requirements(plans)
    words = sum(p.total_words for p in plans)
    print(f"{len(plans)} models, {sum(len(p.slices) for p in plans)} slices, 0 overlaps")
    print(f"{words:,} words = {words / (settings.words_per_minute * 60):.1f} audio-hours")
    print(f"{len(pools)} corpus pools across "
          f"{len({lang for lang, _ in pools})} languages")
    print(f"saved to {path}")
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    from axory.transcripts import preflight

    plans = _plans()
    pairs = sorted(pool_requirements(plans))
    ledger = Ledger()
    try:
        summary = preflight.run(pairs, ledger=ledger, token=settings.hf_token)
    finally:
        ledger.close()
    dead = [k for k, v in summary.items() if v["status"] == "dead"]
    fallback = [k for k, v in summary.items() if v["status"] == "fallback-only"]
    print(f"{len(summary)} pools probed: {len(dead)} dead, {len(fallback)} fallback-only")
    for key in dead:
        print(f"  DEAD {key}")
    print(f"report: {preflight.OUTPUT_PATH}")
    return 1 if dead else 0


def cmd_refspeakers(args: argparse.Namespace) -> int:
    plans = _plans()
    languages = sorted({lang for plan in plans for lang in plan.languages})
    refspeakers.build_index(languages, refresh=args.refresh)
    coverage = refspeakers.coverage_report(languages)
    missing = [lang for lang, info in coverage.items() if not info.get("total")]
    for lang in sorted(coverage):
        info = coverage[lang]
        tiers = ", ".join(f"{tier}={count}" for tier, count in info.get("tiers", {}).items())
        print(f"  {lang:<4} {info.get('total', 0):>6} clips  {tiers}")
    print(f"\n{len(languages) - len(missing)}/{len(languages)} languages have reference audio")
    if missing:
        print(f"no references (cloning models will skip these): {', '.join(missing)}")
    return 0


def cmd_refpool(args: argparse.Namespace) -> int:
    from axory import refpool

    entries = refpool.build(
        args.language, target=args.target, per_speaker=args.per_speaker,
        indicvoices_shards=args.indicvoices_shards,
    )
    speakers = {e.speaker for e in entries}
    by_source: dict[str, int] = {}
    by_gender: dict[str, int] = {}
    for e in entries:
        by_source[e.source] = by_source.get(e.source, 0) + 1
        by_gender[e.gender or "?"] = by_gender.get(e.gender or "?", 0) + 1
    print(f"{len(entries)} reference clips from {len(speakers)} speakers")
    print("  by source: " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    print("  by gender: " + ", ".join(f"{k}={v}" for k, v in sorted(by_gender.items())))
    print(f"  index: {refpool.index_path(args.language)}")
    return 0 if entries else 1


def cmd_pools(args: argparse.Namespace) -> int:
    from axory.transcripts import pools

    plans = _plans()
    requirements = pool_requirements(plans)
    if args.only:
        wanted = {tuple(spec.split("/", 1)) for spec in args.only}
        requirements = {k: v for k, v in requirements.items() if k in wanted}
    if args.scale != 1.0:
        # Building a fraction of every pool is how the smoke test gets real text
        # without waiting for 30 million words to stream in.
        requirements = {k: max(500, int(v * args.scale)) for k, v in requirements.items()}

    ledger = Ledger()
    try:
        statuses = pools.build_all(requirements, ledger=ledger, token=settings.hf_token)
    finally:
        ledger.close()
    by_status: dict[str, int] = {}
    for status in statuses.values():
        by_status[status] = by_status.get(status, 0) + 1
    print(f"{len(statuses)} pools: "
          + ", ".join(f"{n} {s}" for s, n in sorted(by_status.items())))
    for (language, register), status in sorted(statuses.items()):
        if status != pools.POOL_OK:
            print(f"  {status:<8} {language}/{register}")
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    from axory import resolve

    plans = _plans(args.only, args.limit)
    catalog = _catalog()
    frameworks = {plan.slug: plan.framework for plan in plans}
    # Same choice `smoke.probe_model` makes, for the same reason: a Japanese-only
    # model has to be probed in Japanese or it fails on a request the generation
    # pass would never send it.
    languages = {
        plan.slug: (plan.languages[0] if plan.languages else "en") for plan in plans
    }
    entries = [
        catalog[plan.slug] for plan in plans
        if plan.slug in catalog and catalog[plan.slug].get("status") == "ok"
    ]
    excluded = {
        plan.slug: str(catalog[plan.slug].get("reason") or "unsupported")
        for plan in plans
        if plan.slug in catalog
        and catalog[plan.slug].get("status") == "unsupported"
    }
    missing = [p.slug for p in plans if p.slug not in catalog]
    if missing:
        print(f"not in the catalog, skipping: {', '.join(missing)}")

    guard = _guard()
    guard.start()
    try:
        results = resolve.run(
            entries, frameworks=frameworks, languages=languages,
            excluded=excluded, use_llm=not args.no_llm,
            force=args.force, llm_gpu=args.llm_gpu, worker_gpu=args.worker_gpu,
            evict_llm=args.evict_llm,
        )
    finally:
        guard.stop()
    print()
    print(resolve.report(results.values()))
    print(f"\nfull report: {resolve.REPORT_PATH}")
    return 0 if any(r.status == "resolved" for r in results.values()) else 1


def cmd_smoke(args: argparse.Namespace) -> int:
    from axory import mps, smoke

    if args.no_llm:
        # `pool._apply_solver_llm_env` reads this for every worker it spawns, so
        # setting it here reaches the solver in each child. Worth having as a
        # flag: the recipe-writing tier is the slowest way for a model to fail,
        # and with no reachable backend it is four connect timeouts per model.
        os.environ["AXORY_SOLVER_LLM"] = "0"

    plans = _plans(args.only, args.limit)
    catalog = _catalog()
    ledger = Ledger()
    ledger.recover()
    guard = _guard()
    guard.start()
    try:
        # Inside the guard but outside `smoke.run`, so the whole ladder is
        # measured under one server. Starting and stopping it per model would
        # make the first rung of each model pay the server's startup.
        with mps.session(not args.no_mps):
            probes = smoke.run(
                plans, catalog, ledger=ledger, max_instances=args.max_instances,
                quick=args.quick, upload=not args.no_upload, guard=guard,
                clips_per_language=args.clips_per_language,
                force=args.force, reuse_config=args.reuse_config,
            )
    finally:
        guard.stop()
        ledger.close()
    print()
    print(smoke.report(probes))
    print(f"\nfull report: {smoke.REPORT_PATH}")
    failed = [p for p in probes if p.status not in ("ok",)]
    return 1 if len(failed) == len(probes) else 0


def cmd_run(args: argparse.Namespace) -> int:
    from axory import generate, mps, recipes
    from axory.uploader import Uploader

    # A production instance lives for hours, so a one-off compile warmup is
    # free at this scale and worth ~50% more tokens/sec on the two Fish rows —
    # the slowest in the sheet. The smoke ladder deliberately does not set it:
    # it spawns a fresh pool per rung and would pay the warmup at every one,
    # which is why the measured RTFs are the uncompiled ones.
    os.environ["AXORY_TORCH_COMPILE"] = "0" if args.no_compile else "1"

    recipes.sync_once()
    language = (args.language or "").strip().lower()
    plans, targets = _language_pass(
        _plans(args.only, args.limit), language, args.total_hours
    )
    catalog = _catalog()
    ledger = Ledger()
    recovered = ledger.recover()
    if any(recovered.values()):
        log.info("recovered from an unclean stop: %s", recovered)

    uploader = Uploader(ledger).start()
    guard = _guard(uploader)
    guard.start()
    started = time.time()
    wanted = (
        sum(targets.values()) if targets
        else sum(p.target_hours for p in plans)
    )
    alerts.alert(
        "Generation started",
        f"{len(plans)} model(s), target {wanted:.0f} audio-hours"
        + (f" of {language}" if language else ""),
        priority="low",
    )
    try:
        # The instance counts in the ledger were settled by a ladder that ran
        # under MPS, so the run has to reproduce it. Without the server those
        # counts are not merely unoptimal, they are wrong: twelve Orpheus
        # workers time-slicing one card is slower than two.
        with mps.session(not args.no_mps):
            outcomes = generate.run_models(
                plans, catalog, ledger=ledger, uploader=uploader, guard=guard,
                instances=args.instances, batch_size=args.batch_size,
                max_clips=args.max_clips, language=language, targets=targets,
            )
    except KeyboardInterrupt:
        log.warning("interrupted — progress is in the ledger, rerun to resume")
        return 130
    finally:
        guard.stop()
        uploader.close()
        ledger.close()

    text = generate.report(outcomes)
    print()
    print(text)
    log.info("run finished in %.1f h\n%s", (time.time() - started) / 3600.0, text)
    event("run.finished", models=len(outcomes),
          hours=round(sum(o.hours_done for o in outcomes), 2))
    alerts.alert(
        "Generation finished",
        f"{sum(o.hours_done for o in outcomes):.1f} audio-hours from "
        f"{len([o for o in outcomes if o.clips_ok])} model(s)",
        priority="default",
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    ledger = Ledger()
    try:
        models = ledger.models()
        counts = ledger.counts()
        print(f"disk: {diskguard.state()}")
        print("clips: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
        total = 0.0
        target = 0.0
        by_status: dict[str, int] = {}
        for row in models:
            hours = ledger.hours_done(row["slug"])
            total += hours
            target += float(row["target_hours"])
            by_status[row["status"]] = by_status.get(row["status"], 0) + 1
            if args.verbose or row["status"] not in ("pending",):
                print(f"  {row['slug']:<32} {row['status']:<8} "
                      f"{hours:6.2f}/{float(row['target_hours']):<6.1f}h "
                      + (row["reason"] or "")[:60])
        print(f"\n{len(models)} models: "
              + ", ".join(f"{n} {s}" for s, n in sorted(by_status.items())))
        print(f"{total:.2f} of {target:.1f} target audio-hours")
        skips = ledger.skips()
        if skips:
            print(f"\n{len(skips)} recorded skip(s):")
            for row in skips[:40]:
                print(f"  {row['kind']:<16} {row['subject']:<40} {row['reason'][:60]}")
    finally:
        ledger.close()
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axory", description="Synthetic speech dataset generation pipeline",
    )
    parser.add_argument("--log-level", default="", help="DEBUG, INFO, WARNING, ERROR")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check the environment end to end").set_defaults(
        func=cmd_doctor
    )

    catalog = sub.add_parser("catalog", help="resolve the 84 model sources")
    catalog.add_argument("--recheck", action="store_true", help="ignore cached results")
    catalog.add_argument("--only", nargs="*", default=[], metavar="MODEL")
    catalog.set_defaults(func=cmd_catalog)

    sub.add_parser("plan", help="freeze the word allocation").set_defaults(func=cmd_plan)

    sub.add_parser(
        "preflight", help="probe every transcript source before generating"
    ).set_defaults(func=cmd_preflight)

    refs = sub.add_parser("refspeakers", help="index reference speaker audio")
    refs.add_argument("--refresh", action="store_true", help="re-list the bucket")
    refs.set_defaults(func=cmd_refspeakers)

    refpool_cmd = sub.add_parser(
        "refpool", help="build a local pool of real reference speakers (Hindi)")
    refpool_cmd.add_argument("--language", default="hi")
    refpool_cmd.add_argument("--target", type=int, default=2000)
    refpool_cmd.add_argument("--per-speaker", type=int, default=2)
    refpool_cmd.add_argument("--indicvoices-shards", type=int, default=8)
    refpool_cmd.set_defaults(func=cmd_refpool)

    pools = sub.add_parser("pools", help="build the transcript corpus")
    pools.add_argument("--only", nargs="*", default=[], metavar="LANG/REGISTER")
    pools.add_argument("--scale", type=float, default=1.0,
                       help="fraction of the planned size to build (e.g. 0.01)")
    pools.set_defaults(func=cmd_pools)

    resolve = sub.add_parser(
        "resolve",
        help="work out how to load every model and cache the recipes",
    )
    resolve.add_argument("--only", nargs="*", default=[], metavar="MODEL")
    resolve.add_argument("--limit", type=int, default=0)
    resolve.add_argument("--force", action="store_true",
                         help="retry models that already resolved")
    resolve.add_argument("--no-llm", action="store_true",
                         help="skip the local recipe LLM; cached and generic tiers only")
    resolve.add_argument("--llm-gpu", type=int, default=1)
    resolve.add_argument("--worker-gpu", type=int, default=0)
    resolve.add_argument("--evict-llm", action="store_true",
                         help="delete the coder checkpoint afterwards (~31 GB); "
                              "use on the final pass before generation")
    resolve.set_defaults(func=cmd_resolve)

    smoke = sub.add_parser("smoke", help="measure parallelism and upload a clip per model")
    smoke.add_argument("--only", nargs="*", default=[], metavar="MODEL")
    smoke.add_argument("--limit", type=int, default=0)
    smoke.add_argument("--max-instances", type=int, default=0)
    smoke.add_argument("--quick", action="store_true",
                       help="skip the ladder; measure one instance only")
    smoke.add_argument("--no-upload", action="store_true")
    smoke.add_argument(
        "--clips-per-language", type=int, default=0, metavar="N",
        help="generate N clips in every language the model is planned for, "
             "instead of filling one batch from the first language. Audits a "
             "multilingual row end to end; multiplies the upload by the "
             "language count, so it is off by default",
    )
    smoke.add_argument("--no-llm", action="store_true",
                       help="skip the solver's recipe-writing tier")
    smoke.add_argument("--force", action="store_true",
                       help="re-probe models the report already records as ok")
    smoke.add_argument(
        "--reuse-config", action="store_true",
        help="generate with the instance/batch counts the report already "
             "records instead of climbing the ladder again. Pair with --force, "
             "which is what gets past the resume skip; intended for a second "
             "pass that only wants more clips, e.g. --clips-per-language",
    )
    smoke.add_argument(
        "--no-mps", action="store_true",
        help="do not start the CUDA MPS server; workers sharing a GPU will "
             "time-slice it instead, which measured ~60%% slower",
    )
    smoke.set_defaults(func=cmd_smoke)

    run = sub.add_parser("run", help="generate to the planned targets")
    run.add_argument("--only", nargs="*", default=[], metavar="MODEL")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--instances", type=int, default=0, help="override measured value")
    run.add_argument("--batch-size", type=int, default=0)
    run.add_argument("--max-clips", type=int, default=0, help="cap clips per model")
    run.add_argument(
        "--language", default="", metavar="LANG",
        help="generate only this ISO 639-1 language, and measure each model's "
             "target against what it has banked in that language. Models whose "
             "plan does not include it are dropped from the run",
    )
    run.add_argument(
        "--total-hours", type=float, default=0.0, metavar="H",
        help="stop the whole pass at H audio-hours instead of the plan's full "
             "target, split across the models in proportion to what the plan "
             "already gives each of them. Models the smoke report could not "
             "get working are left out of the split, so the H asked for is H "
             "that can actually be produced",
    )
    run.add_argument(
        "--no-compile", action="store_true",
        help="do not let recipes torch.compile their decode step. Costs about "
             "70s of warmup per instance and returns ~50%% more tokens/sec on "
             "the Fish rows; only worth it because a production instance lives "
             "for hours",
    )
    run.add_argument(
        "--no-mps", action="store_true",
        help="do not start the CUDA MPS server; workers sharing a GPU will "
             "time-slice it instead, which measured ~60%% slower",
    )
    run.set_defaults(func=cmd_run)

    status = sub.add_parser("status", help="progress from the ledger")
    status.add_argument("-v", "--verbose", action="store_true")
    status.set_defaults(func=cmd_status)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    settings.ensure_dirs()
    log_path = setup_logging(f"axory-{args.command}", level=args.log_level)
    log.info("axory %s | log: %s", args.command, log_path)
    try:
        return int(args.func(args) or 0)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        log.warning("interrupted")
        return 130
    except Exception as exc:
        log.exception("%s failed", args.command)
        alerts.alert(
            f"axory {args.command} crashed", f"{type(exc).__name__}: {exc}"[:400],
            priority="high",
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
