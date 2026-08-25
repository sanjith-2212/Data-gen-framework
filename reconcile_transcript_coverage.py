"""Cross-provider transcript-coverage reconciliation.

`transcript_planning.py`'s share_mode="shared" only guarantees every source in
a cell gets the same transcript pool at the moment a cell is first planned.
It drifts afterward: a source that fails/quarantines on a specific transcript,
or a source reactivated/added to the cell later (e.g. after an environment
fix), never gets automatically backfilled against transcripts other sources
in the same cell already succeeded on. Different models within one
(dataset_type, language) cell can end up covering different, only partially
overlapping sets of transcripts — undermining "how does every model say the
exact same line," which is the whole point of shared transcript sharing.

This script finds those gaps and queues exactly the jobs needed to close them,
reusing the existing idempotent job-creation path (registry.create_job) rather
than adding any new job-lifecycle machinery.

Global variables:
    TYPES / LANGUAGES: The full cell grid this script reconciles over.

This module defines no classes.
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

load_dotenv()

import registry as reg
import transcript_planning as tp
from plan_from_transcripts import DEFAULT_PROMPT_VERSIONS
from voice_planning import assign_voices_to_transcripts, resolve_voices

# "single" deliberately excluded: this script's whole premise is "every model
# should cover the same shared lines," which is now the opposite of how single
# word cells work (each model has ONE fixed word, assigned by a stable hash of
# its own source_id — see transcript_planning.allocate_single_word_per_source).
# Running this against "single" would treat every OTHER model's word as a
# "gap" and backfill it, undoing that assignment the next time this runs.
TYPES = ("normal", "noise", "mixed")
LANGUAGES = (
    "en", "es", "ru", "hi", "zh",
    "fr", "de", "pt", "it", "uk", "ar", "bn", "ta", "te", "ja", "ko", "vi", "tr", "id", "th",
)


def _cell_reference_and_sources(
    dataset_version: str, dataset_type: str, language: str, db_path: str
) -> tuple[set[str], set[str]]:
    """Union of transcript_ids with >=1 succeeded sample anywhere in this cell,
    and the set of sources that have contributed to it — scoped to prompt
    versions still considered current, so stale/superseded content is never
    used as a backfill target."""
    placeholders = ",".join("?" for _ in DEFAULT_PROMPT_VERSIONS)
    with reg.get_conn(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT DISTINCT j.transcript_id, j.source_id
            FROM jobs j
            JOIN transcripts t ON j.transcript_id = t.transcript_id
            WHERE j.status = 'succeeded'
              AND json_extract(j.generation_config, '$.base_dataset_version') = ?
              AND json_extract(j.generation_config, '$.dataset_type') = ?
              AND json_extract(j.generation_config, '$.language_label') = ?
              AND t.prompt_version IN ({placeholders})
            """,
            [dataset_version, dataset_type, language, *DEFAULT_PROMPT_VERSIONS],
        ).fetchall()
    reference = {r["transcript_id"] for r in rows}
    sources = {r["source_id"] for r in rows}
    return reference, sources


def _source_covered(
    dataset_version: str, dataset_type: str, language: str, source_id: str, db_path: str
) -> set[str]:
    with reg.get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT transcript_id FROM jobs
            WHERE status = 'succeeded' AND source_id = ?
              AND json_extract(generation_config, '$.base_dataset_version') = ?
              AND json_extract(generation_config, '$.dataset_type') = ?
              AND json_extract(generation_config, '$.language_label') = ?
            """,
            [source_id, dataset_version, dataset_type, language],
        ).fetchall()
    return {r["transcript_id"] for r in rows}


def reconcile_cell(
    dataset_version: str,
    dataset_type: str,
    language: str,
    target_pool_size: int,
    hybrid_ratio: float,
    db_path: str,
) -> int:
    reference, sources = _cell_reference_and_sources(
        dataset_version, dataset_type, language, db_path
    )

    if len(reference) < target_pool_size:
        variant = tp.type_to_variant(dataset_type)
        try:
            grown = tp.select_transcript_pool(
                target_pool_size,
                dataset_variant=variant,
                hybrid_ratio=hybrid_ratio,
                language_code=language,
                prompt_versions=DEFAULT_PROMPT_VERSIONS,
                db_path=db_path,
            )
            reference |= set(grown)
        except Exception as exc:
            print(f"  [warn] {dataset_type}/{language}: could not grow pool ({exc})")

    if not reference or not sources:
        return 0

    total_created = 0
    run_id: str | None = None
    for source_id in sorted(sources):
        source = reg.get_source(source_id, db_path=db_path)
        if source is None or source["status"] not in ("approved", "integrated"):
            continue
        covered = _source_covered(dataset_version, dataset_type, language, source_id, db_path)
        missing = sorted(reference - covered)
        if not missing:
            continue
        adapter_key = source["adapter_key"]
        try:
            voice_reg, voice_plan = resolve_voices(adapter_key, 1, 0, api_key=None)
        except Exception as exc:
            print(f"  [skip] {source_id}: no voice plan ({exc})")
            continue
        pairs = assign_voices_to_transcripts(missing, voice_plan)
        if not pairs:
            continue
        if run_id is None:
            run_id = reg.start_pipeline_run(triggered_by="reconcile_transcript_coverage.py")
        for transcript_id, voice_name in pairs:
            transcript_row = reg.get_transcript(transcript_id, db_path=db_path)
            vinfo = voice_reg.get(voice_name, {})
            config = {
                "dataset_version": dataset_version,
                "base_dataset_version": dataset_version,
                "dataset_type": dataset_type,
                "el_voice_id": vinfo.get("el_voice_id"),
                "voice_type": vinfo.get("voice_type"),
                "accent": vinfo.get("accent", "unknown"),
                "from_script_llm": True,
                **tp.planning_tags(
                    dataset_variant=tp.type_to_variant(dataset_type),
                    share_mode="shared",
                    share_ratio=0.5,
                    hybrid_ratio=hybrid_ratio,
                    transcript_row=transcript_row,
                ),
                "language_label": language,
                "cell_language": language,
                "transcript_language_code": (
                    transcript_row["language_code"] if transcript_row else language
                ),
            }
            if adapter_key == "elevenlabs":
                config["model_variant"] = "eleven_multilingual_v2"
            reg.create_job(
                source_id=source_id,
                transcript_id=transcript_id,
                voice_id=voice_name,
                generation_config=config,
                pipeline_run_id=run_id,
                db_path=db_path,
            )
            total_created += 1
        print(
            f"  [{dataset_type}/{language}] {source_id}: queued {len(pairs)} "
            f"missing transcript(s) (had {len(covered)}/{len(reference)})"
        )
    return total_created


def reconcile_all(
    dataset_version: str, samples_per_model: int, hybrid_ratio: float, db_path: str
) -> int:
    grand_total = 0
    for dataset_type in TYPES:
        for language in LANGUAGES:
            grand_total += reconcile_cell(
                dataset_version, dataset_type, language, samples_per_model, hybrid_ratio, db_path
            )
    print(f"TOTAL new coverage-gap jobs queued: {grand_total}")
    return grand_total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reconcile cross-provider transcript coverage for a dataset version."
    )
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--samples-per-model", type=int, default=50)
    p.add_argument("--hybrid-ratio", type=float, default=0.5)
    p.add_argument("--db-path", default=reg.DB_PATH)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    reconcile_all(args.dataset_version, args.samples_per_model, args.hybrid_ratio, args.db_path)
