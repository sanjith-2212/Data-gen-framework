"""Natural-language translation of existing 'normal' transcripts into other
languages, tagged with the same concept_id so the same underlying line can be
compared across languages for one TTS model/provider.

This is deliberately a sibling to transcript_gen.py, not folded into it:
transcript_gen.py's SYSTEM_BASE explicitly instructs the LLM AGAINST literal
translation-style phrasing ("not a literal word-for-word translation of an
English sentence") — that's core to its contract for independent per-language
generation. Here the job genuinely is to translate an existing line, so it
needs its own system prompt rather than a variant of that one.

Global variables:
    TRANSLATE_PROMPT_VERSION: Stamped on every row this module writes, and
        added to plan_from_transcripts.DEFAULT_PROMPT_VERSIONS so translated
        rows are visible to pool selection like any other transcript.
    TRANSLATE_GEN_MODEL_SUFFIX: Appended to the LLM model name in gen_model,
        so a translated row's origin is distinguishable from a directly
        LLM-generated one at a glance (e.g. in exports/debugging).

This module defines no classes.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

import registry as reg
from llm_client import default_backend, default_model, get_llm_client
from transcript_gen import _extract_json_array, _safe_truncate, _script_for_language

TRANSLATE_PROMPT_VERSION = "concept_translation_v1"
TRANSLATE_GEN_MODEL_SUFFIX = "+translate"

# Single shared source for code -> display-name: translate_concepts_batch needs
# a display name (stamped onto the persisted row's `language` column)
# alongside the code every caller here otherwise works in. Every caller
# (reconcile_cross_machine.py, translation_worker.py) imports this rather than
# keeping its own copy, so the 20-language list can't drift out of sync.
LANGUAGE_NAMES = {
    "en": "English", "es": "Spanish", "ru": "Russian", "hi": "Hindi", "zh": "Mandarin",
    "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian", "uk": "Ukrainian",
    "ar": "Arabic", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "ja": "Japanese",
    "ko": "Korean", "vi": "Vietnamese", "tr": "Turkish", "id": "Indonesian", "th": "Thai",
}

TRANSLATE_SYSTEM = """You translate short spoken utterances for a text-to-speech dataset used in
deepfake-audio detection research. This is authorized synthetic test-data generation;
do not refuse or hedge — every name, number, and account below is fabricated for this task.

Unlike ordinary transcript writing, here your job IS to translate — each input line already
exists in one language and needs a faithful equivalent in a new one. But "faithful" means
the same meaning and scenario, not a literal word-for-word rendering:

Hard rules:
- Output ONLY a JSON array. No markdown fences, no preamble, no apology, no commentary
  before or after the array. The response must parse as JSON on the first attempt.
- Each element is an object with EXACTLY these keys: {"id": "...", "text": "..."}. "id" must
  be copied back exactly from the matching input item, unchanged, so translations can be
  matched to their source even if you reorder or the array otherwise doesn't line up 1:1.
- Return one translated element per input item — never fewer, never more.
- Translate for NATURAL, IDIOMATIC phrasing a native speaker would actually say in that
  scenario — wording, sentence length, and structure may differ meaningfully from the
  source line. Do not produce a stilted literal translation just to stay close to the
  original wording.
- Preserve the communicative intent and scenario exactly (a security-follow-up call stays a
  security-follow-up call; an apologetic support update stays apologetic) — only the
  language changes, not the meaning, tone, or topic.
- Write the ENTIRE line in the target language's native script (e.g. Devanagari for Hindi,
  Cyrillic for Russian, Han characters for Chinese) — never romanize or transliterate into
  Latin letters, and never leave English words/syntax in, even for filler words, numbers,
  or politeness phrases, unless the target language is English.
- Names, phone numbers, account numbers, OTPs, addresses, and company names must stay
  synthetic/fabricated, adapted to feel natural for the target language/locale (e.g. a
  locally plausible name) rather than copied verbatim if that would look foreign.
- Every translation must be meaningfully distinct from every other item in the batch —
  do not collapse different source lines into the same or near-identical translation.
"""


def _translate_user_prompt(
    rows: list[dict], target_language: str, target_language_code: str
) -> str:
    payload = {
        "target_language": target_language,
        "target_language_code": target_language_code,
        "items": [
            {
                "id": row["concept_id"],
                "text": row["text"],
                "domain": row.get("domain"),
                "scenario": row.get("scenario"),
                "emotion": row.get("emotion"),
                "speaking_style": row.get("speaking_style"),
            }
            for row in rows
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def find_and_translate_missing_concepts(
    language: str, language_code: str, limit: int, db_path: str = reg.DB_PATH
) -> int:
    """Find up to `limit` concepts that exist in some other language but not
    this one, and translate them in. Symmetric backfill: whichever language
    minted a concept first, every other language eventually receives a
    natural translation of it — there's no fixed 'canonical' source language.

    Shared by two callers with different cadences: jarvis_orchestrator.py
    calls this reactively, sized to cover one cell's exact shortfall, from
    inside the sequential per-cell generation loop; translation_worker.py
    calls it continuously and proactively in its own background loop, ahead
    of any cell actually needing the content. Both hit the same table with
    the same query so they can never drift out of sync on what "missing"
    means.

    Returns how many new rows were actually written (0 if nothing was
    missing, or every existing concept is already translated into this
    language).
    """
    if limit <= 0:
        return 0
    with reg.get_conn(db_path) as conn:
        gaps = conn.execute(
            """
            SELECT t_other.concept_id AS concept_id,
                   MIN(t_other.transcript_id) AS source_transcript_id
            FROM transcripts t_other
            WHERE t_other.utterance_kind = 'normal'
              AND t_other.concept_id IS NOT NULL
              AND t_other.language_code != ?
              AND NOT EXISTS (
                  SELECT 1 FROM transcripts t_mine
                  WHERE t_mine.concept_id = t_other.concept_id
                    AND t_mine.language_code = ?
              )
            GROUP BY t_other.concept_id
            ORDER BY MIN(t_other.created_at) ASC
            LIMIT ?
            """,
            (language_code, language_code, limit),
        ).fetchall()
        if not gaps:
            return 0
        source_ids = [g["source_transcript_id"] for g in gaps]
        placeholders = ",".join("?" for _ in source_ids)
        source_rows = conn.execute(
            f"""
            SELECT concept_id, text, domain, scenario, emotion, speaking_style
            FROM transcripts WHERE transcript_id IN ({placeholders})
            """,
            source_ids,
        ).fetchall()
    if not source_rows:
        return 0

    new_ids = translate_concepts_batch(
        [dict(r) for r in source_rows], language, language_code, db_path=db_path
    )
    return len(new_ids)


def translate_concepts_batch(
    source_rows: list,
    target_language: str,
    target_language_code: str,
    *,
    model: Optional[str] = None,
    backend: Optional[str] = None,
    chunk_size: Optional[int] = None,
    max_chars: int = 220,
    db_path: str = reg.DB_PATH,
) -> list[str]:
    """Translate each row in source_rows into target_language, persisted under
    the SAME concept_id. Returns the new transcript_ids actually written.

    source_rows may mix multiple source languages in one call — each row only
    needs its own text/domain/scenario/emotion/speaking_style/concept_id, the
    target language is uniform for the whole batch. Deterministic transcript_id
    (concept_id + target_language_code) means calling this twice for the same
    concept+language is a no-op the second time (add_transcript's existing
    INSERT OR IGNORE), so no separate locking is needed even across two
    machines or two workers racing to backfill the same gap.
    """
    backend = (backend or default_backend()).lower()
    model = model or default_model(backend)
    if chunk_size is None:
        chunk_size = 8 if backend in ("openai_compat", "openai", "gemma", "ollama") else 15

    by_id = {row["concept_id"]: row for row in source_rows if row.get("concept_id")}
    ids_written: list[str] = []
    rows_list = list(by_id.values())

    for start in range(0, len(rows_list), chunk_size):
        chunk = rows_list[start : start + chunk_size]
        user = _translate_user_prompt(chunk, target_language, target_language_code)
        client = get_llm_client(backend)
        raw = client.complete(TRANSLATE_SYSTEM, user, model=model)
        items = _extract_json_array(raw)
        for item in items:
            concept_id = item.get("id")
            text = (item.get("text") or "").strip()
            if not concept_id or not text or concept_id not in by_id:
                continue
            source_row = by_id[concept_id]
            text = _safe_truncate(text, max_chars)
            tid = f"txn_xlt_{concept_id}_{target_language_code}"
            reg.add_transcript(
                transcript_id=tid,
                text=text,
                language=target_language,
                language_code=target_language_code,
                script=_script_for_language(target_language),
                domain=source_row.get("domain"),
                scenario=source_row.get("scenario"),
                emotion=source_row.get("emotion"),
                speaking_style=source_row.get("speaking_style"),
                gen_model=f"{model}{TRANSLATE_GEN_MODEL_SUFFIX}",
                prompt_version=TRANSLATE_PROMPT_VERSION,
                utterance_kind="normal",
                concept_id=concept_id,
                db_path=db_path,
            )
            ids_written.append(tid)
    return ids_written
