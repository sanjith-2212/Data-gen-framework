"""Cross-MACHINE transcript-coverage reconciliation.

`reconcile_transcript_coverage.py` already solves "every provider covers the
same lines" *within* one `pipeline.db`. Running two independent VMs (two
separate local databases, since SQLite can't safely be shared across
machines) breaks that guarantee across machines: each VM's reconciliation
pass only ever sees its own succeeded jobs, so coverage can drift between
VM-1 and VM-2 exactly the way it used to drift between providers before that
script existed.

This script generalizes the same diff-and-create-job logic across a UNION of
this machine's LOCAL `pipeline.db` and one or more REMOTE db snapshots
(pulled in via `scp` beforehand — this script never opens a network
connection itself). Jobs are always created in the LOCAL db only, since only
this machine's workers can claim from it — the remote db(s) are read-only
reference input.

Run independently on each machine, each pointed at a fresh `scp`'d copy of
the *other* machine's `pipeline.db`:

    # on VM-1, after `scp vm2:.../pipeline.db /tmp/vm2_snapshot.db`
    python reconcile_cross_machine.py --dataset-version datasetversion2_clean \\
        --local-db-path ./pipeline.db --remote-db-path /tmp/vm2_snapshot.db

    # on VM-2, after `scp vm1:.../pipeline.db /tmp/vm1_snapshot.db`
    python reconcile_cross_machine.py --dataset-version datasetversion2_clean \\
        --local-db-path ./pipeline.db --remote-db-path /tmp/vm1_snapshot.db

Global variables:
    TYPES / LANGUAGES: Reused as-is from reconcile_transcript_coverage.py so
        the two scripts can never drift out of sync on the cell grid.

This module defines no classes.
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

load_dotenv()

import reconcile_transcript_coverage as base
import registry as reg
import transcript_planning as tp
from plan_from_transcripts import DEFAULT_PROMPT_VERSIONS
from transcript_translate import LANGUAGE_NAMES
from voice_planning import assign_voices_to_transcripts, resolve_voices

TYPES = base.TYPES
LANGUAGES = base.LANGUAGES
_LANGUAGE_NAMES = LANGUAGE_NAMES  # kept as a local alias, no behavior change


def _union_reference_and_sources(
    dataset_version: str, dataset_type: str, language: str, db_paths: list[str]
) -> tuple[set[str], set[str]]:
    reference: set[str] = set()
    sources: set[str] = set()
    for db_path in db_paths:
        ref, srcs = base._cell_reference_and_sources(dataset_version, dataset_type, language, db_path)
        reference |= ref
        sources |= srcs
    return reference, sources


def reconcile_cell_cross_machine(
    dataset_version: str,
    dataset_type: str,
    language: str,
    target_pool_size: int,
    hybrid_ratio: float,
    local_db_path: str,
    remote_db_paths: list[str],
) -> int:
    reference, sources = _union_reference_and_sources(
        dataset_version, dataset_type, language, [local_db_path, *remote_db_paths]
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
                db_path=local_db_path,
            )
            reference |= set(grown)
        except Exception as exc:
            print(f"  [warn] {dataset_type}/{language}: could not grow pool ({exc})")

    if not reference or not sources:
        return 0

    total_created = 0
    run_id: str | None = None
    for source_id in sorted(sources):
        # Only create jobs for sources this machine actually knows about and
        # can claim for — a remote machine's source_id might not even be a
        # recognized/approved source here (e.g. an adapter only that machine
        # discovered).
        source = reg.get_source(source_id, db_path=local_db_path)
        if source is None or source["status"] not in ("approved", "integrated"):
            continue
        covered = base._source_covered(dataset_version, dataset_type, language, source_id, local_db_path)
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
            run_id = reg.start_pipeline_run(
                triggered_by="reconcile_cross_machine.py", db_path=local_db_path
            )
        for transcript_id, voice_name in pairs:
            # The transcript row itself may only exist on a REMOTE machine
            # (it generated this line, ours never has) — check local first,
            # fall back to remote snapshots so language_code still gets
            # stamped correctly even when the local db lacks this row.
            transcript_row = reg.get_transcript(transcript_id, db_path=local_db_path)
            if transcript_row is None:
                for remote_path in remote_db_paths:
                    transcript_row = reg.get_transcript(transcript_id, db_path=remote_path)
                    if transcript_row is not None:
                        break
                if transcript_row is not None:
                    # jobs.transcript_id is a foreign key into THIS db's own
                    # transcripts table — having the row's data in hand isn't
                    # enough, create_job below would fail with
                    # sqlite3.IntegrityError the moment it tries to insert a
                    # job pointing at a transcript_id this database has never
                    # seen. Copy the row over first, under its original id, so
                    # the reference actually resolves. (Confirmed live: every
                    # run of this cron job was crashing here.)
                    reg.add_transcript(
                        transcript_id=transcript_id,
                        text=transcript_row["text"],
                        language=transcript_row["language"],
                        language_code=transcript_row["language_code"],
                        script=transcript_row["script"],
                        domain=transcript_row["domain"],
                        scenario=transcript_row["scenario"],
                        emotion=transcript_row["emotion"],
                        speaking_style=transcript_row["speaking_style"],
                        gen_model=transcript_row["gen_model"],
                        prompt_version=transcript_row["prompt_version"],
                        utterance_kind=transcript_row["utterance_kind"],
                        speech_variant=transcript_row["speech_variant"],
                        db_path=local_db_path,
                    )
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
                db_path=local_db_path,
            )
            total_created += 1
        print(
            f"  [{dataset_type}/{language}] {source_id}: queued {len(pairs)} "
            f"missing transcript(s) across machines (had {len(covered)}/{len(reference)})"
        )
    return total_created


def translate_missing_concepts_cross_machine(
    languages: list[str], local_db_path: str, remote_db_paths: list[str]
) -> int:
    """A concept minted on one machine (a 'normal' transcript with a fresh
    concept_id — see transcript_gen.py::persist_items) needs a path to reach
    the OTHER machine's languages, since each machine only ever sees its own
    local db during normal operation. This closes that gap: for each language
    this machine owns, find concept_ids known anywhere (local ∪ remote
    snapshots) that aren't translated into this language yet, copy the source
    row in locally first (same fallback shape as reconcile_cell_cross_machine's
    FK fix above — check local, else remote snapshot, `add_transcript` under
    the original id before anything references it), then translate.

    Deliberately extends THIS script rather than reconcile_transcript_coverage.py:
    that script never makes an LLM call — diffing/queuing jobs against
    transcripts that already exist is a different layer than minting new
    transcript rows via translation.
    """
    from transcript_translate import translate_concepts_batch

    total_written = 0
    db_paths = [local_db_path, *remote_db_paths]
    for language_code in languages:
        with reg.get_conn(local_db_path) as conn:
            local_concepts = {
                r["concept_id"]
                for r in conn.execute(
                    "SELECT DISTINCT concept_id FROM transcripts "
                    "WHERE utterance_kind='normal' AND concept_id IS NOT NULL AND language_code=?",
                    (language_code,),
                ).fetchall()
            }

        gaps: dict[str, str] = {}  # concept_id -> source transcript_id
        for db_path in db_paths:
            with reg.get_conn(db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT concept_id, MIN(transcript_id) AS source_transcript_id
                    FROM transcripts
                    WHERE utterance_kind='normal' AND concept_id IS NOT NULL
                      AND language_code != ?
                    GROUP BY concept_id
                    """,
                    (language_code,),
                ).fetchall()
            for r in rows:
                cid = r["concept_id"]
                if cid not in local_concepts and cid not in gaps:
                    gaps[cid] = r["source_transcript_id"]

        if not gaps:
            continue

        source_rows = []
        for concept_id, transcript_id in gaps.items():
            row = reg.get_transcript(transcript_id, db_path=local_db_path)
            if row is None:
                for remote_path in remote_db_paths:
                    row = reg.get_transcript(transcript_id, db_path=remote_path)
                    if row is not None:
                        break
                if row is not None:
                    # Same reasoning as the job-creation FK fix in
                    # reconcile_cell_cross_machine: this machine can't
                    # reference a transcript_id it has never inserted.
                    reg.add_transcript(
                        transcript_id=transcript_id,
                        text=row["text"],
                        language=row["language"],
                        language_code=row["language_code"],
                        script=row["script"],
                        domain=row["domain"],
                        scenario=row["scenario"],
                        emotion=row["emotion"],
                        speaking_style=row["speaking_style"],
                        gen_model=row["gen_model"],
                        prompt_version=row["prompt_version"],
                        utterance_kind=row["utterance_kind"],
                        speech_variant=row["speech_variant"],
                        concept_id=row["concept_id"],
                        db_path=local_db_path,
                    )
            if row is not None:
                source_rows.append(dict(row))

        if not source_rows:
            continue

        target_language = _LANGUAGE_NAMES.get(language_code, language_code)
        new_ids = translate_concepts_batch(
            source_rows, target_language, language_code, db_path=local_db_path
        )
        if new_ids:
            print(f"  [translate] {language_code}: backfilled {len(new_ids)} concept(s)")
        total_written += len(new_ids)
    return total_written


def reconcile_all_cross_machine(
    dataset_version: str,
    samples_per_model: int,
    hybrid_ratio: float,
    local_db_path: str,
    remote_db_paths: list[str],
) -> int:
    grand_total = 0
    for dataset_type in TYPES:
        for language in LANGUAGES:
            grand_total += reconcile_cell_cross_machine(
                dataset_version,
                dataset_type,
                language,
                samples_per_model,
                hybrid_ratio,
                local_db_path,
                remote_db_paths,
            )
    print(f"TOTAL new cross-machine coverage-gap jobs queued: {grand_total}")
    return grand_total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reconcile cross-provider transcript coverage across multiple "
        "machines' independent local databases. Jobs are only ever created in "
        "--local-db-path; --remote-db-path snapshots are read-only reference input "
        "(scp them in yourself before running this)."
    )
    p.add_argument("--dataset-version", required=True)
    p.add_argument(
        "--local-db-path",
        required=True,
        help="This machine's own pipeline.db -- the only db new jobs get created in.",
    )
    p.add_argument(
        "--remote-db-path",
        action="append",
        default=[],
        dest="remote_db_paths",
        help="Path to a scp'd snapshot of another machine's pipeline.db. "
        "Repeat this flag once per remote machine.",
    )
    p.add_argument("--samples-per-model", type=int, default=50)
    p.add_argument("--hybrid-ratio", type=float, default=0.5)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.remote_db_paths:
        raise SystemExit(
            "--remote-db-path is required at least once -- for a single machine, "
            "just use reconcile_transcript_coverage.py instead."
        )
    # Runs first so any concepts that arrive from the other machine this cycle
    # are already in the local db by the time job-queuing below reads it.
    translate_missing_concepts_cross_machine(
        list(LANGUAGES), args.local_db_path, args.remote_db_paths
    )
    reconcile_all_cross_machine(
        args.dataset_version,
        args.samples_per_model,
        args.hybrid_ratio,
        args.local_db_path,
        args.remote_db_paths,
    )
