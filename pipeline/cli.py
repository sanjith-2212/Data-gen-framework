"""Professional CLI for the synthetic audio dataset pipeline.

Usage:
  python -m pipeline --help
  python -m pipeline sources
  python -m pipeline run elevenlabs --samples 20
  python -m pipeline status
  python -m pipeline worker --worker-id w1
  python -m pipeline manifest

Commands are thin: each `_cmd_*` handler parses arguments and delegates to
`pipeline.runners` or the module that owns the work. Imports are deferred into
the handlers so `--help` stays fast and doesn't drag in torch.

Global variables:
    _ROOT: Repo root, inserted at the front of `sys.path` on import. Needed
        because `python -m pipeline` puts the package directory on the path but
        not its parent, and the modules this CLI calls are top-level.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Repo root on sys.path when invoked as `python -m pipeline`
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _cmd_sources(_: argparse.Namespace) -> int:
    from pipeline.runners import list_sources

    list_sources()
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from pipeline.runners import run_source

    run_source(
        args.source,
        samples=args.samples,
        worker_id=args.worker_id,
        plan_only=args.plan_only,
        skip_manifest=args.skip_manifest,
        dataset_variant=args.dataset_variant,
        share_mode=args.share_mode,
        share_ratio=args.share_ratio,
        hybrid_ratio=args.hybrid_ratio,
        languages=args.languages,
        split_strategy=args.split_strategy,
    )
    return 0


def _cmd_seed(_: argparse.Namespace) -> int:
    import registry as reg
    from seed_registry import seed_sources, seed_transcripts, plan_jobs

    reg.init_db(reg.DB_PATH)
    seed_sources()
    print(f"Seeded {len(reg.list_sources())} sources")
    txn_ids = seed_transcripts()
    print(f"Seeded {len(txn_ids)} transcripts")
    run_id = plan_jobs(txn_ids, samples_per_source=2)
    print(f"pipeline_run_id={run_id}")
    print("job status:", reg.job_status_counts(pipeline_run_id=run_id))
    return 0


def _cmd_worker(args: argparse.Namespace) -> int:
    from worker import run_worker

    run_worker(
        args.worker_id or f"worker-{os.getpid()}",
        max_jobs=args.max_jobs,
        idle_sleep=args.idle_sleep,
        stale_after_seconds=args.stale_after_seconds,
        pipeline_run_id=args.pipeline_run_id,
    )
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    from manifest import build_manifests

    summary = build_manifests(split_strategy=args.split_strategy)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_eval_report(args: argparse.Namespace) -> int:
    from eval_report import build_eval_report

    report = build_eval_report(
        manifest_dir=args.manifest_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    from pipeline.matrix import run_dataset_matrix

    ledger = run_dataset_matrix(
        args.source,
        samples=args.samples,
        languages=args.languages,
        plan_only=args.plan_only,
        skip_manifest=args.skip_manifest,
        worker_id=args.worker_id,
        hybrid_ratio=args.hybrid_ratio,
    )
    print(json.dumps(ledger, indent=2, ensure_ascii=False))
    return 0


def _cmd_master_meta(args: argparse.Namespace) -> int:
    from master_metadata import rebuild_combined_master_csv, rebuild_for_source_ids, rebuild_provider
    from pipeline.runners import SOURCES
    import registry as reg

    reg.init_db(reg.DB_PATH)
    if args.provider:
        rebuild_provider(args.provider)
        if args.combined:
            rebuild_combined_master_csv(dataset_version=args.dataset_version)
        return 0
    if args.source:
        meta = SOURCES.get(args.source)
        if not meta:
            raise SystemExit(f"Unknown source {args.source!r}. See: python -m pipeline sources")
        if meta["kind"] == "tts":
            ids = [sid for sid, _ in meta["targets"]]
        else:
            ids = list(meta["targets"])
        rebuild_for_source_ids(ids)
        if args.combined:
            rebuild_combined_master_csv(dataset_version=args.dataset_version)
        return 0

    providers = sorted(
        {
            (s["provider"] or s["adapter_key"])
            for s in reg.list_sources()
            if s["status"] in ("approved", "integrated", "paused")
        }
    )
    for provider in providers:
        rebuild_provider(provider)
    if args.combined:
        rebuild_combined_master_csv(dataset_version=args.dataset_version)
    return 0


def _cmd_jarvis_run(args: argparse.Namespace) -> int:
    from jarvis_orchestrator import main as jarvis_main

    argv = [
        "--dataset-version",
        args.dataset_version,
        "--model-count",
        str(args.model_count),
        "--samples-per-model",
        str(args.samples_per_model),
        "--languages",
        args.languages,
        "--discover-limit",
        str(args.discover_limit),
        "--discover-step",
        str(args.discover_step),
        "--discover-max-limit",
        str(args.discover_max_limit),
        "--hybrid-ratio",
        str(args.hybrid_ratio),
        "--checkpoint",
        args.checkpoint,
        "--worker-id-prefix",
        args.worker_id_prefix,
        "--split-strategy",
        args.split_strategy,
        "--types",
        args.types,
    ]
    if args.dry_run_launcher:
        argv.append("--dry-run-launcher")
    if getattr(args, "remote_mode", False):
        argv.append("--remote-mode")
    return int(jarvis_main(argv) or 0)


def _cmd_discover(args: argparse.Namespace) -> int:
    from discover_models import run_discovery

    run_discovery(
        limit=args.limit,
        github=args.github,
        github_limit=args.github_limit,
    )
    return 0


def _cmd_approve(args: argparse.Namespace) -> int:
    from discover_models import approve_sources

    ids = [s.strip() for s in args.source_ids.split(",") if s.strip()]
    n = approve_sources(
        ids,
        require_commercial_ok=args.commercial_ok,
        adapter_key=args.adapter_key,
    )
    print(f"approved {n} source(s)")
    return 0 if n else 1


def _cmd_export_csv(args: argparse.Namespace) -> int:
    from export_transcripts import export_transcripts_csv

    export_transcripts_csv(
        args.out,
        prompt_version=args.prompt_version,
        gen_model=args.gen_model,
        limit=args.limit,
    )
    return 0


def _cmd_status(_: argparse.Namespace) -> int:
    import registry as reg

    reg.init_db(reg.DB_PATH)
    print(f"Database: {reg.DB_PATH}")
    print("\nJob status:")
    for k, v in sorted(reg.job_status_counts().items()):
        print(f"  {k:12} {v}")
    print("\nSources:")
    for src in reg.list_sources():
        provider = src["provider"] if src["provider"] is not None else "-"
        print(
            f"  {src['source_id']:28}  {src['status']:12}  "
            f"{src['data_class']:10}  {provider}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeline",
        description="Synthetic audio dataset pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python -m pipeline sources
  python -m pipeline run elevenlabs
  python -m pipeline discover --limit 40
  python -m pipeline approve hf_hexgrad_Kokoro-82M --adapter-key openai_tts
  python -m pipeline export-csv --out transcripts.csv
  python -m pipeline status
  python -m pipeline worker --worker-id w1
  python -m pipeline manifest
""",
    )
    p.add_argument("--version", action="version", version="%(prog)s 0.1.0")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("sources", help="List runnable data sources")
    sp.set_defaults(func=_cmd_sources)

    rp = sub.add_parser(
        "run",
        help="Plan full job batch for one source, process the queue, then build manifests",
    )
    rp.add_argument(
        "source",
        help="Shortcut (elevenlabs, bark, ...) or registry source_id (hf_hexgrad_Kokoro-82M)",
    )
    rp.add_argument(
        "-n",
        "--samples",
        type=int,
        default=1000,
        help="Jobs to plan per source target (default: 1000 - full batch)",
    )
    rp.add_argument("--worker-id", default=None, help="Worker id label")
    rp.add_argument(
        "--plan-only",
        action="store_true",
        help="Create jobs but do not start a worker",
    )
    rp.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Skip manifest build after the worker finishes",
    )
    rp.add_argument(
        "--dataset-variant",
        choices=("normal", "near_silent", "hybrid"),
        default="normal",
        help="Dataset B=normal, A=near_silent, C=hybrid (default: normal)",
    )
    rp.add_argument(
        "--share-mode",
        choices=("shared", "unique", "mixed"),
        default="shared",
        help="Transcript sharing across source targets (default: shared)",
    )
    rp.add_argument(
        "--share-ratio",
        type=float,
        default=0.5,
        help="Shared fraction per source when --share-mode=mixed",
    )
    rp.add_argument(
        "--hybrid-ratio",
        type=float,
        default=0.5,
        help="Near-silent fraction when --dataset-variant=hybrid",
    )
    rp.add_argument(
        "--languages",
        default="en",
        help="Comma-separated language codes for balanced quotas (default: en)",
    )
    rp.add_argument(
        "--split-strategy",
        choices=("hash", "held_out_source", "both"),
        default="both",
        help="Manifest split strategy when building at end of run",
    )
    rp.set_defaults(func=_cmd_run)

    sd = sub.add_parser("seed", help="Seed registry sources + small POC job plan")
    sd.set_defaults(func=_cmd_seed)

    wp = sub.add_parser("worker", help="Run a worker against the current job queue")
    wp.add_argument("--worker-id", default=None)
    wp.add_argument("--max-jobs", type=int, default=None)
    wp.add_argument("--idle-sleep", type=float, default=2.0)
    wp.add_argument("--stale-after-seconds", type=int, default=900)
    wp.add_argument("--pipeline-run-id", default=None)
    wp.set_defaults(func=_cmd_worker)

    mp = sub.add_parser("manifest", help="Build train/val/test manifests from passed samples")
    mp.add_argument(
        "--split-strategy",
        choices=("hash", "held_out_source", "both"),
        default="both",
        help="Assign/write hash splits, held-out-source splits, or both",
    )
    mp.set_defaults(func=_cmd_manifest)

    er = sub.add_parser(
        "eval-report",
        help="Build evaluation coverage matrix (variant x share x language x split)",
    )
    er.add_argument("--manifest-dir", default="./manifests")
    er.add_argument("--out-dir", default="./manifests/eval_reports")
    er.set_defaults(func=_cmd_eval_report)

    mx = sub.add_parser(
        "matrix",
        help="Run full dataset variant x share-mode grid for one TTS source",
    )
    mx.add_argument("source", help="TTS source shortcut or registry id")
    mx.add_argument("-n", "--samples", type=int, default=50)
    mx.add_argument("--languages", default="en")
    mx.add_argument("--hybrid-ratio", type=float, default=0.5)
    mx.add_argument("--worker-id", default=None)
    mx.add_argument("--plan-only", action="store_true")
    mx.add_argument("--skip-manifest", action="store_true")
    mx.set_defaults(func=_cmd_matrix)

    mm = sub.add_parser(
        "master-meta",
        help="Rebuild master_meta_data.csv on S3 (auto-run after `pipeline run` too)",
    )
    mm.add_argument(
        "--source",
        default=None,
        help="CLI source name (e.g. huggingface, deepgram, elevenlabs)",
    )
    mm.add_argument(
        "--provider",
        default=None,
        help="Exact S3 provider folder name (e.g. 'Hugging Face', Deepgram)",
    )
    mm.add_argument("--combined", action="store_true", help="Also write master_meta_data_all_languages.csv")
    mm.add_argument("--dataset-version", default=os.getenv("DATASET_VERSION", "v1"))
    mm.set_defaults(func=_cmd_master_meta)

    jr = sub.add_parser(
        "jarvis-run",
        help="Discover runnable HF TTS models and run the full dataset grid with checkpoints",
    )
    jr.add_argument("--dataset-version", required=True)
    jr.add_argument("--model-count", type=int, default=50)
    jr.add_argument("--samples-per-model", type=int, default=50)
    jr.add_argument(
        "--languages",
        default="en,es,ru,hi,zh,fr,de,pt,it,uk",
    )
    jr.add_argument("--discover-limit", type=int, default=40)
    jr.add_argument("--discover-step", type=int, default=20)
    jr.add_argument("--discover-max-limit", type=int, default=200)
    jr.add_argument("--hybrid-ratio", type=float, default=0.5)
    jr.add_argument("--checkpoint", default="./manifests/orchestrator_checkpoint.json")
    jr.add_argument("--worker-id-prefix", default="jarvis")
    jr.add_argument(
        "--types",
        default="normal,noise,mixed,single",
        help="Dataset types: normal, noise, mixed, single",
    )
    jr.add_argument("--dry-run-launcher", action="store_true")
    jr.add_argument("--remote-mode", action="store_true", help=argparse.SUPPRESS)
    jr.add_argument(
        "--split-strategy",
        choices=("hash", "held_out_source", "both"),
        default="both",
    )
    jr.set_defaults(func=_cmd_jarvis_run)

    dp = sub.add_parser(
        "discover",
        help="Scan Hugging Face (and optional GitHub) for TTS models -> status=discovered",
    )
    dp.add_argument("--limit", type=int, default=40, help="Max HF models to scan")
    dp.add_argument("--github", action="store_true", help="Also search GitHub")
    dp.add_argument("--github-limit", type=int, default=20)
    dp.set_defaults(func=_cmd_discover)

    ap = sub.add_parser(
        "approve",
        help="Approve discovered source_id(s) so workers can claim their jobs",
    )
    ap.add_argument(
        "source_ids",
        help="Comma-separated registry source_id values",
    )
    ap.add_argument(
        "--commercial-ok",
        action="store_true",
        help="Only approve sources with commercial_use_ok=1",
    )
    ap.add_argument(
        "--adapter-key",
        default=None,
        help="Set adapter before approve (e.g. openai_tts)",
    )
    ap.set_defaults(func=_cmd_approve)

    ep = sub.add_parser("export-csv", help="Export transcripts table to CSV")
    ep.add_argument("--out", default="transcripts.csv")
    ep.add_argument("--prompt-version", default=None)
    ep.add_argument("--gen-model", default=None)
    ep.add_argument("--limit", type=int, default=None)
    ep.set_defaults(func=_cmd_export_csv)

    st = sub.add_parser("status", help="Show job counts and source statuses")
    st.set_defaults(func=_cmd_status)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)
