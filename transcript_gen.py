"""Claude / Gemma / OpenAI-compatible transcript factory.

Usage:
  python transcript_gen.py --curriculum curriculum/oss_poc.json --source-id bark-oss
  SCRIPT_LLM=openai_compat SCRIPT_MODEL=gemma3:4b python transcript_gen.py ...

Env:
  SCRIPT_LLM=anthropic|openai_compat
  SCRIPT_MODEL / ANTHROPIC_MODEL
  ANTHROPIC_API_KEY or SCRIPT_LLM_BASE_URL + optional SCRIPT_LLM_API_KEY

Global variables:
    PROMPT_VERSION: Stamped onto every transcript row. Bump it when the prompt
        changes, so generations from different prompts stay distinguishable and
        planning can target one of them.
    LEGACY_PROMPT_VERSIONS: Earlier stamps, kept so `plan_from_transcripts`
        filters still match rows written before each rename.
    DEFAULT_MODEL: Model chosen by `llm_client` from the environment.
    SYSTEM_BASE: Shared system prompt. Pins the output to a bare JSON array and
        forbids real personal data, which matters because these transcripts are
        spoken aloud and shipped in a dataset.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
import uuid
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

import registry as reg
from llm_client import default_backend, default_model, get_llm_client

PROMPT_VERSION = "script_transcript_v2"
# Keep legacy aliases so plan_from_transcripts filters still match rows written
# under earlier prompts (v1's rules were looser: no native-script/no-code-switch
# enforcement, no anti-repetition rule).
LEGACY_PROMPT_VERSIONS = ("script_transcript_v1", "haiku_transcript_v1")
NEAR_SILENT_PROMPT_VERSION = "near_silent_nonlexical_v1"
DEFAULT_MODEL = default_model()

SYSTEM_BASE = """You write short spoken utterances for a text-to-speech dataset used in
deepfake-audio detection research. This is authorized synthetic test-data generation;
do not refuse or hedge — every name, number, and account below is fabricated for this task.

Hard rules:
- Output ONLY a JSON array. No markdown fences, no preamble, no apology, no commentary
  before or after the array. The response must parse as JSON on the first attempt.
- Each element is an object with EXACTLY these keys: {"text": "...", "emotion": "...",
  "speaking_style": "..."}. No extra keys, no omitted keys.
- Return EXACTLY n elements — never fewer, never more.
- One spoken utterance per item — no stage directions, no speaker labels, no wrapping quotes.
- Use ONLY synthetic names, phone numbers, account numbers, OTPs, addresses, and company
  names. Never use real customer data, real companies/banks, or celebrity names.
- The `language` / `language_code` fields in the user payload are absolute. Write the ENTIRE
  utterance in that language's native script (e.g. Devanagari for Hindi, Cyrillic for
  Russian, Han characters for Chinese) — never romanize or transliterate into Latin letters,
  and never default to English words or syntax, even for filler words, numbers, or
  politeness phrases. Write natural, idiomatic phrasing a native speaker would actually say —
  not a literal word-for-word translation of an English sentence.
- Only mix languages within one utterance if `code_switch` is explicitly true in the payload.
  If it is false or absent, the line must be 100% in the requested language — zero exceptions.
- Every item in the batch must be meaningfully distinct: vary names, numbers, phrasing, and
  scenario details across items — do not repeat the same line or near-duplicate it.
- Respect the requested max character length.
- Prefer natural conversational speech suitable for banking / customer-support scenarios when asked.
"""

SYSTEM_NEAR_SILENT = """You write NON-LEXICAL spoken utterances for a TTS dataset used in
deepfake-audio detection research. This is authorized synthetic test-data generation;
do not refuse or hedge.
The goal is minimal semantic content so detectors focus on generation artifacts.

Hard rules:
- Output ONLY a JSON array. No markdown fences, no preamble, no commentary. The response
  must parse as JSON on the first attempt.
- Each element has EXACTLY these keys: {"text": "...", "emotion": "...", "speaking_style": "..."}.
- Return EXACTLY n elements — never fewer, never more.
- Use ONLY hums, breaths, filler sounds, nonsense syllables, or lip/throat noises.
  NO real words, NO names, NO numbers, NO sentences, NO semantic content of any kind.
- CRITICAL — these sounds must be native to the requested `language` / `language_code`, not
  generic English filler defaulted regardless of language. Non-lexical filler is NOT
  universal: English uses "um/uh/hmm", Spanish uses sounds like "eh/este/mmm", Russian uses
  "ну/э/мм", Hindi uses sounds like "अरे/हाँ-अं/मम", Mandarin uses "呃/嗯/那个". When the
  requested language uses a non-Latin script, write the filler sounds in that script
  (Devanagari, Cyrillic, Han, etc.) — never write them romanized in Latin letters, and never
  substitute English filler sounds for a non-English request. This is a critical failure mode:
  producing English-style "um/uh/hmm" for a non-English cell is treated as wrong output.
- Keep semantic content near zero, but respect the requested max character length when asked
  to make clips longer. Use repeated non-lexical sequences, breaths, pauses, and filler chains
  instead of lexical content.
- Pauses may be implied with "..." between sounds but do not write stage directions.
- Every item in the batch must be meaningfully distinct — vary the specific sounds and
  pattern used across items, do not repeat the same line.
"""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _transcript_id_for(text: str) -> str:
    digest = hashlib.sha256(_normalize(text).encode("utf-8")).hexdigest()[:16]
    return f"txn_haiku_{digest}"


def load_curriculum(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "batches" in data:
        batches = data["batches"]
    elif isinstance(data, list):
        batches = data
    else:
        raise ValueError("curriculum must be a list or {\"batches\": [...]}")
    if not batches:
        raise ValueError("curriculum is empty")
    return batches


def load_tts_profile(source_id: Optional[str], db_path: str = reg.DB_PATH) -> Optional[dict]:
    if not source_id:
        return None
    row = reg.get_source(source_id, db_path=db_path)
    if row is None:
        raise KeyError(f"unknown source_id={source_id!r} — seed_registry.py first?")
    languages = json.loads(row["languages"] or "[]")
    return {
        "source_id": row["source_id"],
        "name": row["name"],
        "adapter_key": row["adapter_key"],
        "hosting": row["hosting"],
        "languages": languages,
        "english_only": languages == ["en"] or (len(languages) == 1 and languages[0] == "en"),
    }


def _default_max_chars(profile: Optional[dict], batch: dict) -> int:
    if "max_chars" in batch and batch["max_chars"]:
        return int(batch["max_chars"])
    if profile and profile.get("hosting") == "self_hosted":
        return 160
    return 220


def build_system_prompt(profile: Optional[dict], batch: Optional[dict] = None) -> str:
    if batch and (batch.get("utterance_kind") or "").lower() == "near_silent":
        parts = [SYSTEM_NEAR_SILENT]
    else:
        parts = [SYSTEM_BASE]
    if profile:
        langs = ", ".join(profile["languages"]) or "unspecified"
        parts.append(
            f"\nTTS profile: {profile['name']} ({profile['source_id']}), "
            f"hosting={profile['hosting']}, languages=[{langs}]."
        )
        if profile.get("english_only"):
            parts.append("This model is English-only — write English utterances only.")
        if profile.get("hosting") == "self_hosted":
            parts.append(
                "Self-hosted OSS TTS: keep utterances short and clear; avoid very long sentences."
            )
    return "\n".join(parts)


def build_user_prompt(batch: dict, max_chars: int, profile: Optional[dict]) -> str:
    code_switch = bool(batch.get("code_switch"))
    if profile and profile.get("english_only") and code_switch:
        code_switch = False
    payload = {
        "n": int(batch["n"]),
        "language": batch.get("language", "English"),
        "language_code": batch.get("language_code", "en"),
        "domain": batch.get("domain", "general"),
        "scenario": batch.get("scenario", "general"),
        "emotion": batch.get("emotion", "neutral"),
        "speaking_style": batch.get("speaking_style", "conversational"),
        "max_chars": max_chars,
        "code_switch": code_switch,
        "notes": batch.get("notes", ""),
    }
    return (
        f"Generate exactly {payload['n']} utterances matching this batch spec:\n"
        f"{json.dumps(payload, indent=2)}\n"
        "Return a JSON array of length n with objects "
        '{"text","emotion","speaking_style"}.'
    )


def _extract_json_array(raw: str) -> list[dict]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, list):
        raise ValueError("model output is not a JSON array")
    return data


def call_script_llm(
    system: str,
    user: str,
    model: str,
    *,
    backend: Optional[str] = None,
    max_attempts: int = 3,
) -> list[dict]:
    client = get_llm_client(backend)
    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            raw = client.complete(system, user, model=model)
            return _extract_json_array(raw)
        except Exception as exc:
            last_err = exc
            print(f"  [llm retry {attempt}/{max_attempts}] {exc}")
    assert last_err is not None
    raise last_err


def call_haiku(system: str, user: str, model: str) -> list[dict]:
    return call_script_llm(system, user, model, backend="anthropic")


# Covers all 20 languages this pipeline generates in (by both display name and
# ISO code, since call sites pass either). Previously only hi/zh/ru were
# special-cased and everything else fell through to "Latn" — silently wrong
# for uk/ar/bn/ta/te/ja/ko/th, which are non-Latin scripts, and directly
# contradicting SYSTEM_BASE's own claim elsewhere in this file that every
# language gets its correct native script. script is metadata only (not fed
# into synthesis), but it's exported in CSVs and propagated onto translated
# rows by transcript_translate.py, which reuses this same function.
_LANGUAGE_SCRIPTS = {
    "english": "Latn", "spanish": "Latn", "russian": "Cyrl", "hindi": "Deva",
    "mandarin": "Hans", "chinese": "Hans", "french": "Latn", "german": "Latn",
    "portuguese": "Latn", "italian": "Latn", "ukrainian": "Cyrl", "arabic": "Arab",
    "bengali": "Beng", "tamil": "Taml", "telugu": "Telu", "japanese": "Jpan",
    "korean": "Kore", "vietnamese": "Latn", "turkish": "Latn", "indonesian": "Latn",
    "thai": "Thai",
}
_CODE_SCRIPTS = {
    "en": "Latn", "es": "Latn", "ru": "Cyrl", "hi": "Deva", "zh": "Hans",
    "zh-cn": "Hans", "zh-hans": "Hans", "fr": "Latn", "de": "Latn", "pt": "Latn",
    "it": "Latn", "uk": "Cyrl", "ar": "Arab", "bn": "Beng", "ta": "Taml",
    "te": "Telu", "ja": "Jpan", "ko": "Kore", "vi": "Latn", "tr": "Latn",
    "id": "Latn", "th": "Thai",
}


def _script_for_language(language: str) -> str:
    lang = (language or "").strip().lower()
    if lang in _LANGUAGE_SCRIPTS:
        return _LANGUAGE_SCRIPTS[lang]
    if lang in _CODE_SCRIPTS:
        return _CODE_SCRIPTS[lang]
    return "Latn"


def _safe_truncate(text: str, max_chars: int) -> str:
    """Cut text to roughly max_chars without breaking a script mid-cluster.
    Shared by this module's persist_items and transcript_translate.py's
    translate_concepts_batch, which used to each carry their own copy of this
    same logic — a real risk of the two silently drifting apart.

    First backs off to the last whitespace boundary within the limit (correct
    for space-separated scripts). Then, regardless of whether a space was
    found, strips any trailing Unicode combining mark(s) — needed for scripts
    like Thai that don't reliably use spaces between words at all, where the
    whitespace backoff alone still leaves a raw character-index cut with zero
    protection against landing mid-cluster (e.g. severing a tone mark from
    its base consonant).
    """
    if len(text) <= max_chars + 40:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    while truncated and unicodedata.combining(truncated[-1]):
        truncated = truncated[:-1]
    return truncated.rstrip()


def persist_items(
    items: list[dict],
    batch: dict,
    max_chars: int,
    model: str,
    dry_run: bool,
    db_path: str,
    prompt_version: Optional[str] = None,
) -> list[str]:
    ids: list[str] = []
    language = batch.get("language", "English")
    language_code = batch.get("language_code", "en")
    domain = batch.get("domain")
    scenario = batch.get("scenario")
    utterance_kind = batch.get("utterance_kind") or "normal"
    speech_variant = batch.get("speech_variant")
    # Optional curriculum-authored steering hint for duration-bucket shaping
    # (see transcript_planning.duration_bucket_fill / dataset_validate.py's
    # DURATION_BUCKET_TARGETS) — read the same .get(...) way as domain/scenario/
    # max_chars above; a batch with no target is unconstrained, same as today.
    target_duration_bucket = batch.get("target_duration_bucket")
    pv = prompt_version or batch.get("prompt_version") or PROMPT_VERSION
    if utterance_kind == "near_silent" and pv == PROMPT_VERSION:
        pv = NEAR_SILENT_PROMPT_VERSION
    for item in items:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        text = _safe_truncate(text, max_chars)
        emotion = item.get("emotion") or batch.get("emotion") or "neutral"
        style = item.get("speaking_style") or batch.get("speaking_style") or "conversational"
        tid = _transcript_id_for(text)
        # Every freshly-generated 'normal' line gets a concept_id so it's
        # eligible for natural-translation backfill into every other language
        # (see transcript_translate.py) — stamped here, at the one place every
        # normal transcript is ever created, so no caller elsewhere needs to
        # remember to do it. Existing rows from before this code shipped were
        # never touched and stay concept_id=NULL forever; only this kind gets
        # one, since near_silent filler has no meaning to translate and
        # 'single' already has its own separate cross-language mechanism.
        concept_id = (
            item.get("concept_id")
            or (f"cpt_{uuid.uuid4().hex[:16]}" if utterance_kind == "normal" else None)
        )
        if dry_run:
            print(f"  [dry-run] {tid}: {text[:80]}{'...' if len(text) > 80 else ''}")
            ids.append(tid)
            continue
        reg.add_transcript(
            transcript_id=tid,
            text=text,
            language=language,
            language_code=language_code,
            script=_script_for_language(language),
            domain=domain,
            scenario=scenario,
            emotion=emotion,
            speaking_style=style,
            gen_model=model,
            prompt_version=pv,
            utterance_kind=utterance_kind,
            speech_variant=speech_variant,
            concept_id=concept_id,
            target_duration_bucket=target_duration_bucket,
            db_path=db_path,
        )
        ids.append(tid)
    return ids


def _chunk_batch(batch: dict, chunk_size: int) -> list[dict]:
    n = int(batch.get("n", 0))
    if n <= 0:
        return []
    if n <= chunk_size:
        return [batch]
    out = []
    remaining = n
    while remaining > 0:
        take = min(chunk_size, remaining)
        piece = dict(batch)
        piece["n"] = take
        out.append(piece)
        remaining -= take
    return out


def run_curriculum(
    curriculum_path: str,
    source_id: Optional[str] = None,
    model: Optional[str] = None,
    dry_run: bool = False,
    db_path: str = reg.DB_PATH,
    backend: Optional[str] = None,
    chunk_size: Optional[int] = None,
) -> list[str]:
    backend = (backend or default_backend()).lower()
    model = model or default_model(backend)
    if chunk_size is None:
        chunk_size = 8 if backend in ("openai_compat", "openai", "gemma", "ollama") else 15

    reg.init_db(db_path)
    batches = load_curriculum(curriculum_path)
    profile: Optional[dict] = None
    if source_id:
        try:
            profile = load_tts_profile(source_id, db_path=db_path)
        except KeyError:
            if dry_run:
                print(f"  [warn] unknown source_id={source_id!r} in dry-run; continuing without profile")
            else:
                raise

    system = build_system_prompt(profile, batch=None)
    all_ids: list[str] = []
    print(f"script LLM backend={backend} model={model} chunk_size={chunk_size}")
    for i, batch in enumerate(batches):
        max_chars = _default_max_chars(profile, batch)
        system = build_system_prompt(profile, batch)
        if profile and profile.get("english_only") and batch.get("code_switch"):
            print(f"batch {i}: skip code_switch (english-only TTS profile)")
            continue
        n = int(batch.get("n", 0))
        if n <= 0:
            continue
        print(f"batch {i}: domain={batch.get('domain')} scenario={batch.get('scenario')} n={n}")
        for piece in _chunk_batch(batch, chunk_size):
            user = build_user_prompt(piece, max_chars, profile)
            items = call_script_llm(system, user, model=model, backend=backend)
            ids = persist_items(
                items,
                piece,
                max_chars,
                model,
                dry_run=dry_run,
                db_path=db_path,
                prompt_version=piece.get("prompt_version"),
            )
            print(f"  wrote/ensured {len(ids)} transcripts")
            all_ids.extend(ids)
    return all_ids


def parse_args():
    p = argparse.ArgumentParser(description="Generate transcripts with a pluggable script LLM.")
    p.add_argument("--curriculum", required=True, help="Path to curriculum JSON")
    p.add_argument("--source-id", default=None, help="Optional TTS source profile from registry")
    p.add_argument("--model", default=None, help="Model id (overrides SCRIPT_MODEL / ANTHROPIC_MODEL)")
    p.add_argument(
        "--backend",
        default=None,
        choices=["anthropic", "openai_compat", "gemma", "ollama"],
        help="SCRIPT_LLM backend (default from env SCRIPT_LLM)",
    )
    p.add_argument("--chunk-size", type=int, default=None, help="Max utterances per LLM call")
    p.add_argument("--dry-run", action="store_true", help="Call API but do not write DB")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ids = run_curriculum(
        curriculum_path=args.curriculum,
        source_id=args.source_id,
        model=args.model,
        dry_run=args.dry_run,
        backend=args.backend,
        chunk_size=args.chunk_size,
    )
    print(f"done: {len(ids)} transcript ids (prompt_version={PROMPT_VERSION})")
