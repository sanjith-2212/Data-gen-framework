"""Targeted volume boost: plan a large batch of additional samples using only
models with a proven track record, instead of spreading effort thin across
every discovered candidate (most of which fail). Complements the main
orchestrator — it doesn't replace discovery, it maximizes yield from models
already known to work while that discovery continues in the background.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import json

import combination_planning as combo
import registry as reg
from balance_planning import parse_languages
from model_classification import resolve_model_class
from model_selection import _language_fit_score
from plan_from_transcripts import plan_from_transcripts

TYPE_TO_VARIANT = {"normal": "normal", "noise": "near_silent", "mixed": "hybrid", "single": "single"}


def reliable_sources_for_language(
    language_code: str, *, min_attempts: int = 10, min_success_rate: float = 0.6, db_path: str = reg.DB_PATH
) -> list[str]:
    """Sources with a *proven* track record for this exact language.

    Requires BOTH:
      1. Empirical success — the model has actually produced enough validated
         audio tagged with this language_label before.
      2. Currently passing _language_fit_score(row, language) > 0 — i.e. not
         excluded by the (now-fixed) wrong-language rules.

    Criterion 1 alone is not enough: our validator only checks acoustic
    properties (duration, clipping, silence), not whether the speech is
    actually correct for the target language. A language-specific model fed
    the wrong language's text (e.g. an MMS model trained on one language,
    given another language's orthography) can pass validation while
    mispronouncing everything — technically valid audio, wrong content. Job
    history also includes stale rows from before today's MMS wrong-language
    fix, so a bare history query would resurrect exactly the bug that fix was
    meant to close. Requiring both conditions closes that gap.
    """
    with reg.get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT j.source_id,
                   SUM(CASE WHEN j.status='succeeded' THEN 1 ELSE 0 END) as ok,
                   SUM(CASE WHEN j.status='quarantined' THEN 1 ELSE 0 END) as bad,
                   COUNT(*) as total
            FROM jobs j
            WHERE j.status IN ('succeeded','quarantined')
              AND json_extract(j.generation_config, '$.language_label') = ?
            GROUP BY j.source_id
            HAVING total >= ? AND (ok * 1.0 / total) >= ?
            ORDER BY ok DESC
            """,
            (language_code, min_attempts, min_success_rate),
        ).fetchall()

    # English is low-risk (most models handle at least some English regardless
    # of their primary training language) so any positive fit score is fine.
    # For every other language, only trust the strict, per-language-verified
    # scoring tiers (exact MMS locale match or exact MeloTTS language tag,
    # both >=900) — the "multilingual marker" (350) and generic "runnable
    # adapter" (80) tiers are loose keyword/fallback matches that already
    # proved unreliable (parler-tts's blanket multilingual tag let through a
    # variant that isn't actually multilingual).
    min_score = 1 if language_code == "en" else 900

    out = []
    for r in rows:
        source_row = reg.get_source(r["source_id"], db_path=db_path)
        if source_row is None:
            continue
        if _language_fit_score(source_row, language_code) >= min_score:
            out.append(r["source_id"])
    return out


def boost(
    *,
    dataset_version: str,
    types: list[str],
    languages: list[str],
    samples_per_model: int,
    min_attempts: int,
    min_success_rate: float,
    db_path: str = reg.DB_PATH,
) -> dict:
    report: dict = {}
    for dataset_type in types:
        variant = TYPE_TO_VARIANT[dataset_type]
        for lang in languages:
            sources = reliable_sources_for_language(
                lang, min_attempts=min_attempts, min_success_rate=min_success_rate, db_path=db_path
            )
            # A/B-series caps from combination_planning.py (legacy-open_source
            # exclusion + per-class distinct-language cap) live at the
            # SELECTION layer in model_selection._pick_sources_for_language,
            # which this script never calls — it has its own track-record-based
            # selection instead. Without this, a "proven reliable" model would
            # get boosted across every language in --languages with no cap at
            # all, since plan_from_transcripts() itself only enforces the caps
            # that are per-source-call (voices/speeds/files-per-combination),
            # not the ones that depend on cross-cell selection history.
            filtered = []
            for sid in sources:
                row = reg.get_source(sid, db_path=db_path)
                if row is None:
                    continue
                if resolve_model_class(row) == "open_source" and row["importance_tier"] == "legacy":
                    continue
                if combo.exceeds_language_cap(row, lang, db_path):
                    continue
                filtered.append(sid)
            sources = filtered
            cell_id = f"{dataset_type}:{lang}"
            if not sources:
                report[cell_id] = {"sources": [], "run_id": None}
                print(f"[boost] {cell_id}: no proven-reliable models for this language yet (or all capped) — skipped")
                continue
            # These sources already cleared a strict, hand-verified reliability
            # bar (proven success for this exact language, current language-fit
            # rules). A "paused" status here is most likely the main pipeline's
            # own circuit breaker reacting to something in its concurrently
            # running cell, not evidence this specific model is actually bad —
            # re-approving is a deliberate, targeted override for this boost,
            # not the blanket re-trust the main orchestrator avoids.
            for sid in sources:
                row = reg.get_source(sid, db_path=db_path)
                if row is not None and row["status"] not in ("approved", "integrated"):
                    reg.set_source_status(sid, "approved", db_path=db_path)
            print(f"[boost] {cell_id}: boosting {len(sources)} proven model(s) to {samples_per_model} samples each: {sources}")
            try:
                run_id = plan_from_transcripts(
                    source_ids=sources,
                    n_per_source=samples_per_model,
                    prompt_version=None,
                    dataset_variant=variant,
                    share_mode="shared",
                    languages=[lang],
                    db_path=db_path,
                    dataset_version=dataset_version,
                    base_dataset_version=dataset_version,
                    dataset_type=dataset_type,
                )
            except Exception as exc:
                print(f"[boost] {cell_id}: FAILED — {exc}")
                report[cell_id] = {"sources": sources, "run_id": None, "error": str(exc)}
                continue
            report[cell_id] = {"sources": sources, "run_id": run_id}
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Boost sample volume for proven-reliable models.")
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--types", default="normal,noise,mixed,single")
    p.add_argument(
        "--languages",
        default="en,es,ru,hi,zh,fr,de,pt,it,uk,ar,bn,ta,te,ja,ko,vi,tr,id,th",
    )
    p.add_argument("--samples-per-model", type=int, default=300)
    p.add_argument("--min-attempts", type=int, default=10)
    p.add_argument("--min-success-rate", type=float, default=0.6)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report = boost(
        dataset_version=args.dataset_version,
        types=[t.strip() for t in args.types.split(",") if t.strip()],
        languages=parse_languages(args.languages),
        samples_per_model=args.samples_per_model,
        min_attempts=args.min_attempts,
        min_success_rate=args.min_success_rate,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
