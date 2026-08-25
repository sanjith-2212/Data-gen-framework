"""Plan generation jobs from Haiku (or other) transcripts onto chosen TTS sources.

Pairs existing transcripts with voices and writes one pending job per pairing.
Nothing is synthesized here — that's `worker.py`'s job.

Global variables:
    DEFAULT_PROMPT_VERSIONS: Prompt stamps selected when the caller doesn't
        name one. Includes the legacy stamps alongside the current one so rows
        written before each rename are still picked up.

This module defines no classes.
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

load_dotenv()

import registry as reg
import transcript_planning as tp
import combination_planning as combo
from bulk_seed_transcripts import SINGLE_WORD_PROMPT_VERSION
from transcript_gen import (
    LEGACY_PROMPT_VERSIONS,
    NEAR_SILENT_PROMPT_VERSION,
    PROMPT_VERSION as SCRIPT_PROMPT_VERSION,
)
from transcript_translate import TRANSLATE_PROMPT_VERSION
from speed_planning import SPEED_CAPABLE_ADAPTERS, resolve_speed_plan
from voice_planning import (
    GENDER_NEUTRAL_MODELS,
    MAX_VOICE_SHARE,
    VOICE_CAP_EXEMPT_ADAPTERS,
    assign_voices_to_transcripts,
    resolve_voices,
)

DEFAULT_PROMPT_VERSIONS = (
    SCRIPT_PROMPT_VERSION,
    *LEGACY_PROMPT_VERSIONS,
    NEAR_SILENT_PROMPT_VERSION,
    SINGLE_WORD_PROMPT_VERSION,
    TRANSLATE_PROMPT_VERSION,
)


def _build_job_config(
    transcript_id: str,
    voice_name: str,
    *,
    source_id: str,
    adapter_key: str,
    voice_reg: dict,
    cell_language: str | None,
    dataset_version: str | None,
    base_dataset_version: str | None,
    dataset_type: str | None,
    dataset_variant: str,
    share_mode: str,
    share_ratio: float,
    hybrid_ratio: float,
    db_path: str,
    combo_caps: dict | None = None,
    combo_variation_share: float | None = None,
    combo_counts: dict | None = None,
) -> dict | None:
    """Everything one planned (transcript, voice) pairing needs stamped onto its
    job's generation_config. Returns None to skip this pairing entirely (B4's
    files-per-combination cap already hit its limit for this exact
    voice/language/speed/prompt-category tuple) — callers must check for None
    before calling reg.create_job.

    `combo_caps`/`combo_variation_share`/`combo_counts` are combination_planning.py's
    B3/B4 cap context, computed once per SOURCE by the caller (not per
    pairing) and threaded straight through; all default to None, which skips
    B3/B4 entirely and reproduces pre-cap behavior exactly (dormant-safe).

    Pulled out of plan_from_transcripts()'s main loop (where it used to be an
    unbroken ~55-line block interleaving version tagging, voice info, the
    voice-cap audit trail, planning_tags(), an elevenlabs-only special case,
    and speed sampling) so each concern is visible as its own step instead of
    one flat block.
    """
    transcript_row = reg.get_transcript(transcript_id, db_path=db_path)
    vinfo = voice_reg.get(voice_name, {})
    transcript_language = (transcript_row["language_code"] if transcript_row else None) or "en"
    target_language = cell_language or transcript_language
    config = {
        "dataset_version": dataset_version,
        "base_dataset_version": base_dataset_version or dataset_version,
        "dataset_type": dataset_type or "normal",
        "el_voice_id": vinfo.get("el_voice_id"),
        "voice_type": vinfo.get("voice_type"),
        "accent": vinfo.get("accent", "unknown"),
        "from_script_llm": True,
        # Audit trail for the voice-share cap (voice_planning._distribute_capped):
        # whether this adapter is exempted (single-voice/no-cloning-hook models)
        # and what cap was targeted for models the cap actually applies to.
        "voice_cap_exempt": adapter_key in VOICE_CAP_EXEMPT_ADAPTERS,
        "voice_share_target": MAX_VOICE_SHARE,
        **tp.planning_tags(
            dataset_variant=dataset_variant,
            share_mode=share_mode,
            share_ratio=share_ratio,
            hybrid_ratio=hybrid_ratio,
            transcript_row=transcript_row,
        ),
        # Cell target language always wins for S3 pathing/grouping, even if the
        # transcript actually used was a fallback in a different language (e.g.
        # English filled in when the target-language pool came up short) —
        # planning_tags() sets language_label from the transcript's own
        # language_code, which must not override the cell's real language.
        # This assignment must stay AFTER the planning_tags() spread above —
        # see registry.upsert_row_from_sidecar's own dataset_version-clobber
        # incident for why a "later key in the same dict literal wins" ordering
        # bug here is a real, not theoretical, risk.
        "language_label": target_language,
        "cell_language": target_language,
        "transcript_language_code": transcript_language,
    }
    if adapter_key == "elevenlabs":
        config["model_variant"] = "eleven_multilingual_v2"
    # Only set at all for adapters with a real speed parameter (see
    # speed_planning.py) — omitted entirely otherwise, never defaulted to 1.0,
    # so it's unambiguous downstream whether speed was ever actually requested
    # for this job. B3: max_speeds/variation_share both None (no cap
    # configured for this source's class) reproduces the original unbounded
    # histogram exactly — see resolve_speed_plan's docstring.
    if adapter_key in SPEED_CAPABLE_ADAPTERS:
        config["requested_speed"] = resolve_speed_plan(
            f"{transcript_id}:{source_id}",
            max_speeds=(combo_caps or {}).get("max_speeds"),
            variation_share=combo_variation_share,
        )

    # B4: files-per-combination cap, keyed on the exact tuple this job would
    # land on. combo_counts is None whenever the caller didn't precompute it
    # (e.g. this source's class has no max_files_per_combination set at all) —
    # skip the check entirely rather than querying per-pairing.
    if combo_counts is not None:
        category = combo.category_for_transcript(
            transcript_row["domain"] if transcript_row else None,
            transcript_row["scenario"] if transcript_row else None,
        )
        key = (voice_name, target_language, config.get("requested_speed"), category)
        if combo.exceeds_files_per_combination_cap(combo_counts, key, combo_caps):
            return None
        combo_counts[key] = combo_counts.get(key, 0) + 1
    return config


def plan_from_transcripts(
    source_ids: list[str],
    n_per_source: int | dict[str, int],
    prompt_version: str | None = None,
    gen_model: str | None = None,
    *,
    dataset_version: str | None = None,
    base_dataset_version: str | None = None,
    dataset_type: str | None = None,
    dataset_variant: str = "normal",
    share_mode: str = "shared",
    share_ratio: float = 0.5,
    hybrid_ratio: float = 0.5,
    languages: list[str] | None = None,
    utterance_kind: str | None = None,
    pool_offset: int = 0,
    db_path: str = reg.DB_PATH,
) -> str:
    reg.init_db(db_path)
    from seed_registry import seed_sources

    seed_sources()

    active_sources: list[str] = []
    for source_id in source_ids:
        source = reg.get_source(source_id, db_path=db_path)
        if source is None:
            print(f"  [skip] unknown source_id={source_id}")
            continue
        if source["status"] not in ("approved", "integrated"):
            print(f"  [skip] {source_id} status={source['status']} (not claimable)")
            continue
        active_sources.append(source_id)

    if not active_sources:
        raise RuntimeError("no claimable sources in --source-ids")

    # Normalize to a per-source budget map so the rest of this function has one
    # shape to deal with — a bare int expands to the same value for every
    # source, reproducing today's flat-quota behavior exactly (see
    # allocation_planning.py's module docstring).
    if isinstance(n_per_source, dict):
        n_per_source_map = {sid: max(0, int(n_per_source.get(sid, 0))) for sid in active_sources}
    else:
        n_per_source_map = {sid: int(n_per_source) for sid in active_sources}
    n_max = max(n_per_source_map.values()) if n_per_source_map else 0

    pool_need = tp.pool_size_for_allocation_variable(
        n_per_source_map, len(active_sources), share_mode=share_mode, share_ratio=share_ratio
    )
    prompt_versions = None if prompt_version else DEFAULT_PROMPT_VERSIONS
    pool = tp.select_transcript_pool(
        pool_need,
        dataset_variant=dataset_variant,
        hybrid_ratio=hybrid_ratio,
        utterance_kind=utterance_kind,
        languages=languages,
        prompt_version=prompt_version,
        prompt_versions=prompt_versions,
        gen_model=gen_model,
        offset=pool_offset,
        db_path=db_path,
    )
    # A "single word" cell means each model is known for saying ONE word
    # consistently, not sampling the whole vocabulary — share_mode="shared"
    # would instead give every source the identical full word list, which is
    # exactly backwards for this variant. See allocate_single_word_per_source.
    # Both branches allocate against n_max (the largest per-source budget) and
    # get truncated per-source right after — see pool_size_for_allocation_variable's
    # docstring for why.
    if dataset_variant == "single":
        allocation = tp.allocate_single_word_per_source(
            pool, active_sources, n_per_source=n_max, db_path=db_path
        )
    else:
        allocation = tp.allocate_transcripts_for_sources(
            pool,
            active_sources,
            share_mode=share_mode,
            share_ratio=share_ratio,
            n_per_source=n_max,
        )
    allocation = {sid: ids[: n_per_source_map[sid]] for sid, ids in allocation.items()}

    run_id = reg.start_pipeline_run(triggered_by="plan_from_transcripts.py", db_path=db_path)
    cell_language = languages[0] if languages and len(languages) == 1 else None
    combo_variation_share = combo.speed_variation_share()
    created = 0
    scheduled = 0
    for source_id in active_sources:
        source = reg.get_source(source_id, db_path=db_path)
        adapter_key = source["adapter_key"]
        txn_ids = allocation[source_id]
        n_this_source = n_per_source_map[source_id]
        female = n_this_source // 2
        male = n_this_source - female
        if adapter_key in GENDER_NEUTRAL_MODELS:
            female, male = n_this_source, 0
        # B1/B5 — distinct-voice-count cap (voice-cloning's own
        # max_source_speakers when voice_cloning=1, else the source's class'
        # max_voices). None -> uncapped, skip the used-voices query entirely.
        combo_caps = combo.caps_for_source(source)
        max_voices = combo.max_voices_for_source(source)
        used = combo.used_voices(source_id, db_path) if max_voices is not None else None
        try:
            voice_reg, voice_plan = resolve_voices(
                adapter_key, female, male, api_key=None,
                max_distinct_voices=max_voices, used_voices=used,
            )
        except Exception as exc:
            print(f"  [skip] {source_id}: no voice plan ({exc})")
            continue
        # B4 — files-per-combination cap. None whenever this source's class has
        # no max_files_per_combination set, so _build_job_config skips the
        # per-pairing check entirely rather than paying for an unused query.
        combo_counts = combo.combination_counts(source_id, db_path) if combo_caps.get("max_files_per_combination") else None
        pairs = assign_voices_to_transcripts(txn_ids, voice_plan)
        for transcript_id, voice_name in pairs:
            config = _build_job_config(
                transcript_id,
                voice_name,
                source_id=source_id,
                adapter_key=adapter_key,
                voice_reg=voice_reg,
                cell_language=cell_language,
                dataset_version=dataset_version,
                base_dataset_version=base_dataset_version,
                dataset_type=dataset_type,
                dataset_variant=dataset_variant,
                share_mode=share_mode,
                share_ratio=share_ratio,
                hybrid_ratio=hybrid_ratio,
                db_path=db_path,
                combo_caps=combo_caps,
                combo_variation_share=combo_variation_share,
                combo_counts=combo_counts,
            )
            if config is None:
                continue
            speaker_row = reg.get_speaker_for_voice(source_id, voice_name, db_path=db_path)
            job_id = reg.create_job(
                source_id=source_id,
                transcript_id=transcript_id,
                voice_id=voice_name,
                generation_config=config,
                pipeline_run_id=run_id,
                speaker_key=speaker_row["speaker_key"] if speaker_row else None,
                db_path=db_path,
            )
            scheduled += 1
            if reg.job_belongs_to_run(job_id, run_id, db_path=db_path):
                created += 1
            if scheduled <= 8 or scheduled % 50 == 0:
                print(f"  job {job_id}  source={source_id}  voice={voice_name}")

    print(f"pipeline_run_id={run_id}")
    print("job status counts:", reg.job_status_counts(pipeline_run_id=run_id, db_path=db_path))
    print(f"planned_pairs_this_call~={created} (scheduled={scheduled})")
    return run_id


def parse_args():
    p = argparse.ArgumentParser(description="Plan jobs from generated transcripts onto TTS sources.")
    p.add_argument(
        "--source-ids",
        required=True,
        help="Comma-separated source_id list, e.g. bark-oss,chatterbox-oss",
    )
    p.add_argument("--n-per-source", type=int, default=20)
    p.add_argument(
        "--prompt-version",
        default=None,
        help="Filter transcripts by prompt_version (default: script_transcript_v1 + haiku_transcript_v1)",
    )
    p.add_argument("--gen-model", default=None, help="Optional exact gen_model filter")
    p.add_argument(
        "--no-prompt-filter",
        action="store_true",
        help="Do not filter by prompt_version (use --gen-model or latest transcripts only)",
    )
    p.add_argument(
        "--dataset-variant",
        choices=tp.DATASET_VARIANTS,
        default="normal",
        help="Dataset B=normal, A=near_silent, C=hybrid mix (default: normal)",
    )
    p.add_argument(
        "--share-mode",
        choices=tp.SHARE_MODES,
        default="shared",
        help="Transcript sharing across sources: shared, unique, or mixed",
    )
    p.add_argument(
        "--share-ratio",
        type=float,
        default=0.5,
        help="Fraction of each source's budget that is shared when --share-mode=mixed",
    )
    p.add_argument(
        "--languages",
        default="en",
        help="Comma-separated language codes for balanced quotas (default: en)",
    )
    p.add_argument(
        "--hybrid-ratio",
        type=float,
        default=0.5,
        help="Fraction of near_silent transcripts when --dataset-variant=hybrid",
    )
    p.add_argument(
        "--utterance-kind",
        choices=(*tp.UTTERANCE_KINDS,),
        default=None,
        help="Optional explicit utterance_kind filter (overrides dataset-variant kind selection)",
    )
    p.add_argument(
        "--dataset-version",
        default=None,
        help="Optional explicit dataset version to write into job generation_config (for correct S3 prefixing).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sources = [s.strip() for s in args.source_ids.split(",") if s.strip()]
    prompt_version = None if args.no_prompt_filter else args.prompt_version
    from balance_planning import parse_languages

    plan_from_transcripts(
        source_ids=sources,
        n_per_source=args.n_per_source,
        prompt_version=prompt_version,
        gen_model=args.gen_model,
        dataset_version=args.dataset_version,
        dataset_variant=args.dataset_variant,
        share_mode=args.share_mode,
        share_ratio=args.share_ratio,
        hybrid_ratio=args.hybrid_ratio,
        languages=parse_languages(args.languages),
        utterance_kind=args.utterance_kind,
    )
