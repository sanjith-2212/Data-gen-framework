"""Which candidate TTS models are even usable, and which ones best fit a given
language cell — split out of jarvis_orchestrator.py.

This is a model-SELECTION concern (which models are viable candidates, and how
they rank for one language), distinct from the cell/checkpoint/subprocess
orchestration jarvis_orchestrator.py itself is responsible for. The three
module-global caches below (_SESSION_EXCLUDED, _DEAD_SOURCE_CACHE +
_DENYLIST_CACHE, _TRACK_RECORD_CACHE) are private to the functions in this
file — jarvis_orchestrator.py's cell loop only ever calls in via plain
arguments (db_path, candidate_sources, language_code, dataset_type), so moving
this logic here changes nothing about how it's invoked.

This module defines no classes.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import combination_planning as combo
import registry as reg
from model_classification import resolve_model_class

REPO_ROOT = Path(__file__).resolve().parent

# Hub repos that are poor fits for unattended Jarvis automation (GGUF, heavy git
# installs, voice-clone stacks, realtime stacks, etc.).
_UNSUITABLE_HF_FLAGS = (
    "gguf",
    "onnx",
    "coreml",
    "mlx-community",
    "mlx_community",
    "q4_k",
    "q4-",
    "q8_",
    "q8-",
    "q4",
    "q8",
    "voxcpm",
    "llama.cpp",
    "realtime",
    "voiceclone",
    "cosyvoice",
    "fun-cosyvoice",
    "funaudio",
    "openbmb/",
    "higgs-audio",
    "higgs-tts",
    "moss-tts",
    "qwen3-tts",
    "fishaudio/",
    "sesame/csm",
    "indextts",
    "index-tts",
    "vibevoice",
    "f5-tts",
    "e2-tts",
    "omnivoice",
    "kimi-audio",
    "neutts",
    "serveurperso/",
    "audio-cpp",
    "canopylabs/orpheus",
    "dia-1.6b",
    "supertonic",
    "swivid/",
    "coqui/xtts",
    "zonos",
    "isaiahbjork/orpheus",
    "unsloth/orpheus",
)
_PREFERRED_ADAPTERS = ("bark", "chatterbox", "vallex", "capacitron")
_RUNNABLE_ADAPTERS = _PREFERRED_ADAPTERS + ("hf_tts",)
_SELF_HOSTED_ADAPTERS = _RUNNABLE_ADAPTERS


def _source_blob(row) -> str:
    return " ".join(
        str(row[key] or "")
        for key in ("source_id", "name", "source_url", "provider")
    ).lower()


def _is_unsuitable_hf_model(row) -> bool:
    low = _source_blob(row)
    if any(
        ok in low
        for ok in (
            "f5-tts_russian",
            "coqui/xtts",
            "nari-labs/dia2",
            "dia2-2b",
        )
    ):
        return False
    return any(flag in low for flag in _UNSUITABLE_HF_FLAGS)


_MMS_LANG_SUFFIX = {
    "eng": "en",
    "spa": "es",
    "hin": "hi",
    "fra": "fr",
    "deu": "de",
    "ita": "it",
    "por": "pt",
    "rus": "ru",
    "ukr": "uk",
    "cmn": "zh",
    "zho": "zh",
    "jpn": "ja",
    "kor": "ko",
    "ara": "ar",
    "ben": "bn",
    "tam": "ta",
    "tel": "te",
    "vie": "vi",
    "tur": "tr",
    "ind": "id",
    "tha": "th",
}
_MELOTTS_LANG_TAG = {
    "en": "english",
    "es": "spanish",
    "zh": "chinese",
    "hi": "hindi",
    "fr": "french",
    "ja": "japanese",
    "ko": "korean",
}
_LANG_MARKERS: dict[str, tuple[str, ...]] = {
    "en": ("english", "eng", "ljspeech", "libritts", "ljs", "en-us", "en_us"),
    "es": ("spanish", "spa", "español", "espanol", "es-es", "es_es", "castellano", "latam", "es_419"),
    "ru": ("russian", "rus", "ru-ru", "ru_ru", "русск"),
    "hi": ("hindi", "hin", "indic", "devanagari", "svara", "veena", "bharat", "hi-in", "hi_in"),
    "zh": ("chinese", "cmn", "mandarin", "zh-cn", "zh_cn", "zh-tw", "putonghua", "普通话"),
    "fr": ("french", "fra", "fr-fr", "fr_fr", "français", "francais"),
    "de": ("german", "deu", "ger", "de-de", "de_de", "deutsch"),
    "pt": ("portuguese", "por", "pt-br", "pt_br", "pt-pt", "pt_pt", "português", "portugues", "brazilian"),
    "it": ("italian", "ita", "it-it", "it_it", "italiano"),
    "uk": ("ukrainian", "ukr", "uk-ua", "uk_ua", "українськ"),
    "ar": ("arabic", "ara", "ar-sa", "ar_sa", "ar-eg"),
    "bn": ("bengali", "ben", "bangla", "bn-bd", "bn_bd", "bn-in", "bn_in"),
    "ta": ("tamil", "tam", "ta-in", "ta_in"),
    "te": ("telugu", "tel", "te-in", "te_in"),
    "ja": ("japanese", "jpn", "ja-jp", "ja_jp", "日本語"),
    "ko": ("korean", "kor", "ko-kr", "ko_kr", "한국어"),
    "vi": ("vietnamese", "vie", "vi-vn", "vi_vn", "tiếng việt", "tieng viet"),
    "tr": ("turkish", "tur", "tr-tr", "tr_tr", "türkçe", "turkce"),
    "id": ("indonesian", "ind", "id-id", "id_id", "bahasa indonesia"),
    "th": ("thai", "tha", "th-th", "th_th", "ภาษาไทย"),
}
_MULTILINGUAL_MARKERS = (
    "multilingual",
    "multi-lingual",
    "multi_lang",
    "xtts",
    "seamless-m4t",
    "magpie_tts",
    "parler-tts",
    "chatterbox",
    "tada-3b-ml",
    "gwen-tts",
    "outetts",
    "m4t-medium",
    "m4t-large",
)


_MMS_LOCALE_RE = re.compile(r"mms-tts-([a-z]{3})\b")


def _mms_target_language(row) -> Optional[str]:
    blob = _source_blob(row)
    for suffix, lang in _MMS_LANG_SUFFIX.items():
        if f"mms-tts-{suffix}" in blob:
            return lang
    return None


def _is_unmapped_mms_model(row) -> bool:
    """True for an MMS locale model whose language code isn't in our known
    suffix map (e.g. mms-tts-bod, mms-tts-fas, mms-tts-heb, ...). Facebook's
    MMS project ships one repo per one of ~1100 languages; _MMS_LANG_SUFFIX
    only lists the handful relevant to us, so any *other* locale would
    otherwise fall through to the generic "runnable adapter" fallback score
    below and get treated as equally fit for every target language, even
    though it can only ever speak its own single language."""
    blob = _source_blob(row)
    return bool(_MMS_LOCALE_RE.search(blob)) and _mms_target_language(row) is None


def _looks_multilingual(blob: str) -> bool:
    return any(marker in blob for marker in _MULTILINGUAL_MARKERS)


def _language_fit_score(row, language_code: str) -> int:
    """Higher = better fit. -1 = never use for this language cell."""
    if _skip_for_remote(row):
        return -1
    lang = (language_code or "").lower()
    blob = _source_blob(row)
    mms_lang = _mms_target_language(row)
    if mms_lang is not None:
        return 1000 if mms_lang == lang else -1
    if _is_unmapped_mms_model(row):
        return -1

    for other_lang, tag in _MELOTTS_LANG_TAG.items():
        if other_lang != lang and f"melotts-{tag}" in blob:
            return -1

    score = 0
    melotts_tag = _MELOTTS_LANG_TAG.get(lang)
    if melotts_tag and f"melotts-{melotts_tag}" in blob:
        score += 900

    for marker in _LANG_MARKERS.get(lang, ()):
        if marker in blob:
            score += 400
            break

    if _looks_multilingual(blob):
        score += 350

    adapter_key = str(row["adapter_key"] or "")
    if adapter_key in _PREFERRED_ADAPTERS:
        score += 120

    if lang == "en" and any(
        hint in blob for hint in ("speecht5", "vits-ljs", "suno/bark", "ljspeech", "libritts")
    ):
        score += 200

    if score == 0 and adapter_key in _RUNNABLE_ADAPTERS:
        if any(
            f"mms-tts-{suffix}" in blob
            for suffix, code in _MMS_LANG_SUFFIX.items()
            if code != lang
        ):
            return -1
        score = 80

    return score if score > 0 else -1


def _source_supports_cell_language(row, language_code: str) -> bool:
    return _language_fit_score(row, language_code) > 0


def _can_use_in_cell(row, language_code: str) -> bool:
    return _language_fit_score(row, language_code) > 0


def _try_add_source(
    chosen: list[str],
    seen_repos: set[str],
    sid: str,
    db_path: str,
) -> bool:
    if sid in chosen:
        return False
    row = reg.get_source(sid, db_path=db_path)
    if row is None:
        return False
    repo_key = _hub_repo_key(row)
    if repo_key in seen_repos:
        return False
    chosen.append(sid)
    seen_repos.add(repo_key)
    return True


# Sources proven bad (paused/quarantined) during *this* orchestrator process.
# Reset per process; see _pick_sources_for_language / _update_session_excluded.
# Keyed by (source_id, dataset_type) — NOT source_id alone: a model that fails
# on full sentences (normal/mixed) may work fine on a single word (single) or
# non-lexical filler (noise), since those send very different text. Excluding
# it from every remaining type in the run because it failed once for a
# completely different kind of input starved "single" of every candidate that
# had already been touched by an earlier type — this exact bug emptied every
# language's single-word cell down to "no selected models support language".
_SESSION_EXCLUDED: set[tuple[str, str]] = set()


def _update_session_excluded(cell_sources: list[str], dataset_type: str, db_path: str) -> None:
    for sid in cell_sources:
        row = reg.get_source(sid, db_path=db_path)
        if row is not None and str(row["status"] or "") in ("paused", "quarantined", "deprecated"):
            _SESSION_EXCLUDED.add((sid, dataset_type))


# Cached per orchestrator run: a source excluded here never gets a chance to
# change its record during the run, and mid-run degradation is already covered
# by the circuit breaker plus _SESSION_EXCLUDED, so re-querying per cell would
# only add load without changing an answer.
_DEAD_SOURCE_CACHE: dict[str, bool] = {}

# Cross-machine verdicts, one source_id per line ('#' comments allowed). Read
# once per run; edit the file (or set RETRY_DEAD_SOURCES=1) to re-open one.
DEAD_SOURCES_FILE = REPO_ROOT / "dead_sources.txt"
_DENYLIST_CACHE: Optional[set[str]] = None


def _denylisted_sources() -> set[str]:
    global _DENYLIST_CACHE
    if _DENYLIST_CACHE is None:
        entries: set[str] = set()
        try:
            for line in DEAD_SOURCES_FILE.read_text(encoding="utf-8").splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    entries.add(line)
        except FileNotFoundError:
            pass
        except Exception as exc:
            print(f"  [warn] could not read {DEAD_SOURCES_FILE}: {exc}")
        _DENYLIST_CACHE = entries
    return _DENYLIST_CACHE


def _is_proven_dead(sid: str, db_path: str) -> bool:
    """True when a source has been tried hard and has never once produced.

    _SESSION_EXCLUDED only remembers within a single orchestrator run, and
    activate_only() re-approves candidates at cell start, so without a
    persisted check every restart resurrects the same broken models and pays
    their full resolve cost (Hub download + LLM recipe writing + isolated venv
    build) all over again. Measured on VM-1: 13 such sources had burned ~8300
    job attempts between them for zero clips.

    Judged on track record rather than on the persisted `status` column
    deliberately — that keeps the property the status-based check was avoiding
    (a source that only ever failed because of a since-fixed bug must not be
    locked out forever): one single success anywhere in its history clears it,
    and RETRY_DEAD_SOURCES=1 re-opens everything after a fix worth re-testing.
    """
    if os.getenv("RETRY_DEAD_SOURCES", "").strip() in ("1", "true", "yes"):
        return False
    if sid in _DEAD_SOURCE_CACHE:
        return _DEAD_SOURCE_CACHE[sid]
    # Each machine keeps its own pipeline.db, so evidence gathered on one is
    # invisible to the other: VM-2 was re-learning from scratch that XTTS-v2 is
    # unusable while VM-1 already had 930 failed attempts on record. This file
    # carries that verdict across machines so a lesson is only paid for once.
    if sid in _denylisted_sources():
        _DEAD_SOURCE_CACHE[sid] = True
        return True
    threshold = int(os.getenv("DEAD_SOURCE_QUARANTINE_THRESHOLD", "25"))
    dead = False
    try:
        with reg.get_conn(db_path) as conn:
            ok = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE source_id=? AND status='succeeded'",
                (sid,),
            ).fetchone()[0]
            bad = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE source_id=? AND status='quarantined'",
                (sid,),
            ).fetchone()[0]
        dead = ok == 0 and bad >= threshold
    except Exception:
        # Never let a bookkeeping query decide a source is unusable.
        dead = False
    _DEAD_SOURCE_CACHE[sid] = dead
    return dead


_TRACK_RECORD_CACHE: dict[str, int] = {}


def _track_record_bonus(sid: str, db_path: str) -> int:
    """Ranking nudge favouring sources that have actually delivered before.

    Scaled well below the language-fit tiers in _language_fit_score so it never
    overrides "this model can speak this language"; it only breaks ties among
    models that are equally suitable. Cached for the same reason as
    _DEAD_SOURCE_CACHE — the ordering decision only needs to be made once per
    run, and mid-run degradation is the circuit breaker's job.
    """
    if sid in _TRACK_RECORD_CACHE:
        return _TRACK_RECORD_CACHE[sid]
    bonus = 0
    try:
        with reg.get_conn(db_path) as conn:
            ok = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE source_id=? AND status='succeeded'",
                (sid,),
            ).fetchone()[0]
            bad = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE source_id=? AND status='quarantined'",
                (sid,),
            ).fetchone()[0]
        if ok > 0:
            # Proven it can produce at all — the expensive unknown is gone.
            bonus += 250
            # Reward consistency too, so a reliable model outranks a flaky one
            # that merely succeeded once.
            if ok >= bad:
                bonus += 100
        elif bad > 0:
            # Tried and never delivered, but not yet at the _is_proven_dead
            # threshold: still worth attempting, just last.
            bonus -= 150
    except Exception:
        bonus = 0
    _TRACK_RECORD_CACHE[sid] = bonus
    return bonus


def _is_mms_source_row(row) -> bool:
    blob = " ".join(
        str(row[key] or "") for key in ("source_id", "name", "source_url")
    ).lower()
    return "mms-tts" in blob or "facebook/mms" in blob


def _pick_sources_for_language(
    candidates: list[str],
    language_code: str,
    target_count: int,
    db_path: str,
    *,
    dataset_type: Optional[str] = None,
    quiet: bool = False,
) -> list[str]:
    """Auto-pick the top-scoring Hub models for one language — no curated seed lists."""
    lang = (language_code or "").lower()
    ranked: list[tuple[int, int, str, str]] = []
    for sid in candidates:
        # A source already proven bad earlier in *this* orchestrator run, for
        # this *same* dataset_type (circuit breaker trip, Hub-access rejection
        # during a prior cell of the same type) must not be re-selected —
        # activate_only() would otherwise blindly re-approve it, wasting
        # another full install/LLM-recipe-solve attempt on something already
        # known-bad this session. Deliberately session-scoped (not a persisted
        # DB-status check): pipeline.db is long-lived across dataset versions
        # with no auto-unpause, so excluding by persisted status would
        # permanently lock out sources that only failed due to bugs since
        # fixed. Deliberately NOT excluded across other dataset_types — see
        # the module-level comment on _SESSION_EXCLUDED.
        if dataset_type is not None and (sid, dataset_type) in _SESSION_EXCLUDED:
            continue
        # Persisted counterpart to the session check above: skips models whose
        # own history proves they never produce, so restarts stop re-paying
        # their resolve cost. See _is_proven_dead for why this is judged on
        # track record rather than status, and how to re-open one.
        if _is_proven_dead(sid, db_path):
            continue
        row = reg.get_source(sid, db_path=db_path)
        if row is None:
            continue
        # Legacy/low-priority open-source models are excluded from generation
        # entirely (not just budget-reduced, which is what importance_tier=
        # 'legacy' meant before this) — a deliberate user decision, reusing
        # the existing tier vocabulary rather than inventing a new field.
        # Must live HERE (at selection time), not as sources.status='paused':
        # pipeline.runners.activate_only() force-re-approves any source_id
        # that re-enters cell_sources/keep regardless of prior status, so a
        # status-based exclusion would be silently undone the moment
        # selection let it back in — the filter has to prevent it from ever
        # being selected in the first place.
        if resolve_model_class(row) == "open_source" and row["importance_tier"] == "legacy":
            continue
        # B2 — per-class distinct-language-count cap (config/combination_caps.json's
        # max_languages). An already-used language never counts against this
        # (see exceeds_language_cap's docstring) — only fresh cross-cell
        # expansion into additional languages is capped, so a model already
        # generating a language keeps generating it even after its language
        # slots fill up.
        if combo.exceeds_language_cap(row, lang, db_path):
            continue
        # MMS's tokenizer can't handle pure non-lexical filler, so
        # worker.py::_prepare_tts_text substitutes a fixed English anchor
        # phrase for MMS + near_silent jobs. Rather than ship "well mm hmm"
        # into every language's near_silent audio, exclude MMS from ever
        # being selected for a pure "noise" (near_silent) cell — other model
        # families that can actually produce localized non-lexical filler
        # cover it instead.
        if dataset_type == "noise" and _is_mms_source_row(row):
            continue
        fit = _language_fit_score(row, lang)
        if fit < 0:
            continue
        # Language fit alone can't tell a workhorse from a money pit: a model
        # that has failed hundreds of times scores identically to one that
        # reliably produces, so cells kept spending their wall clock re-paying
        # the resolve cost (Hub download + LLM recipe + isolated venv build) of
        # models that rarely or never pay off. Measured on VM-2: two workers sat
        # in model setup for minutes while the whole machine produced 1 clip in
        # 5 minutes.
        #
        # Deliberately a bonus rather than a filter, and deliberately smaller
        # than the language-fit tiers above, so it only reorders models that are
        # otherwise equally good for this language. Unproven models still get
        # picked when there aren't enough proven ones, which keeps newly
        # discovered models reachable instead of freezing the roster.
        fit += _track_record_bonus(sid, db_path)
        adapter_key = str(row["adapter_key"] or "")
        source_name = str(row["name"] or "")
        ranked.append(
            (
                fit,
                _adapter_rank(adapter_key, source_name),
                source_name.lower(),
                sid,
            )
        )
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))

    chosen: list[str] = []
    seen_repos: set[str] = set()
    for fit, _rank, _name, sid in ranked:
        if len(chosen) >= target_count:
            break
        if _try_add_source(chosen, seen_repos, sid, db_path) and not quiet:
            print(f"  [auto-pick {lang} score={fit}] {sid}")

    if len(chosen) < target_count and not quiet:
        print(
            f"  [warn] language={lang}: only {len(chosen)}/{target_count} "
            "models after auto-pick — discovery will keep scanning"
        )
    return chosen[:target_count]


def _all_languages_have_enough(
    candidates: list[str],
    languages: list[str],
    target_count: int,
    db_path: str,
) -> bool:
    for lang in languages:
        picks = _pick_sources_for_language(
            candidates, lang, target_count, db_path, quiet=True
        )
        if len(picks) < target_count:
            return False
    return True


_RELIABLE_HF_HINTS = (
    "microsoft/speecht5",
    "parler-tts/",
    "suno/bark",
    "kakao-enterprise/vits-ljs",
    "facebook/mms-tts-",
    "myshell-ai/melotts-",
    "coqui/xtts",
    "nvidia/magpie",
    "seamless-m4t",
)


def _adapter_rank(adapter_key: str, source_name: str = "") -> int:
    low = source_name.lower()
    if any(hint in low for hint in _RELIABLE_HF_HINTS):
        return -5
    if adapter_key in _PREFERRED_ADAPTERS:
        return 5
    if adapter_key == "hf_tts":
        return 10
    if adapter_key == "kokoro":
        return 40
    return 20


def _is_hf_hub_source(row) -> bool:
    return str(row["source_id"] or "").startswith("hf_")


def _hub_repo_key(row) -> str:
    name = str(row["name"] or "").strip().lower()
    if "/" in name:
        return name
    url = str(row["source_url"] or "").strip().lower()
    if "huggingface.co/" in url:
        return url.split("huggingface.co/", 1)[1].strip("/")
    return str(row["source_id"] or "").lower()


def _skip_for_remote_reason(row) -> Optional[str]:
    if _is_unsuitable_hf_model(row):
        return "unsuitable_hf_model: matches curated blocklist (GGUF/ONNX/quantized/heavy-git-install/etc.)"
    adapter_key = str(row["adapter_key"] or "")
    hosting = str(row["hosting"] or "")
    if adapter_key == "kokoro" and hosting == "api":
        if not (os.getenv("KOKORO_API_URL") or os.getenv("OPENAI_TTS_API_URL")):
            return "kokoro_api_not_configured: no KOKORO_API_URL/OPENAI_TTS_API_URL set"
    return None


def _skip_for_remote(row) -> bool:
    if _is_unsuitable_hf_model(row):
        return True
    adapter_key = str(row["adapter_key"] or "")
    hosting = str(row["hosting"] or "")
    # Kokoro discovery entries are HTTP API clients; skip unless a server URL is configured.
    if adapter_key == "kokoro" and hosting == "api":
        if not (os.getenv("KOKORO_API_URL") or os.getenv("OPENAI_TTS_API_URL")):
            return True
    return False
