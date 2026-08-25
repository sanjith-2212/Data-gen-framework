"""Voice-plan math lifted out of the old run_script.py driver.

Only the pure, source-agnostic pieces survive: which voices a model has, and how to
split a sample budget across them. The old driver's imperative loop (mp.Process upload
daemons, flat CSV ledger, sequential-per-model execution) does not — it doesn't compose
with concurrent job-claiming workers, so it's replaced by registry.py + worker.py rather
than patched.

Global variables:
    MODEL_VOICE_REGISTRY: adapter_key -> list of voice dicts, each with `name`,
        `el_voice_id`, `voice_type` (0 female / 1 male / -1 unknown), and
        `accent`. Built from the maps in `voice_ids.py` for models with real
        speaker catalogues; single-speaker and prompt-driven models get one
        synthetic entry so the planning code has something to distribute over.
    MODEL_VOICE_FETCHER: adapter_key -> callable returning live voices, used in
        preference to the static registry. Only ElevenLabs has one, since its
        usable voices depend on the account.
    ELEVENLABS_VARIANTS: Selectable ElevenLabs model aliases.
    GENDER_NEUTRAL_MODELS: Adapters whose voices carry no reliable gender, so a
        female/male split is meaningless and the budget is spread evenly
        instead.

This module defines no classes.
"""
import os
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from voice_ids import (
    BARK_VOICE_MAP,
    DEEPGRAM_VOICE_MAP,
    ELEVENLABS_MODEL_MAP,
    ELEVENLABS_VOICE_MAP,
    KOKORO_VOICE_MAP,
    VALLEX_VOICE_MAP,
    fetch_el_voices,
)


def _from_map(voice_map: Dict) -> List[Dict]:
    """Normalize a `voice_ids` map into voice dicts.

    Handles both shapes those maps come in: a plain `name -> voice_type`, and
    ElevenLabs' `name -> (provider_voice_id, voice_type)`.
    """
    result = []
    for name, val in voice_map.items():
        if isinstance(val, tuple):
            el_id, vtype = val
        else:
            el_id, vtype = name, int(val)
        result.append({"name": name, "el_voice_id": el_id, "voice_type": vtype, "accent": "unknown"})
    return result


MODEL_VOICE_REGISTRY: Dict[str, List[Dict]] = {
    "bark": _from_map(BARK_VOICE_MAP),
    "deepgram": _from_map(DEEPGRAM_VOICE_MAP),
    "elevenlabs": _from_map(ELEVENLABS_VOICE_MAP),
    "kokoro": _from_map(KOKORO_VOICE_MAP),
    "openai_tts": [
        {"name": "default", "el_voice_id": "default", "voice_type": -1, "accent": "unknown"}
    ],
    "hf_tts": [
        {"name": "default", "el_voice_id": "default", "voice_type": -1, "accent": "unknown"}
    ],
    "capacitron": [{"name": "blizzard2013_female", "el_voice_id": "blizzard2013_female",
                    "voice_type": 0, "accent": "unknown"}],
    "chatterbox": [{"name": "chatterbox_default", "el_voice_id": "chatterbox_default",
                    "voice_type": -1, "accent": "unknown"}],
    # Was hardcoded to a single synthetic entry despite VALLEX_VOICE_MAP already
    # defining 10 real named/gendered speakers (dingzhen, paimon, en_male_1/2,
    # en_female_1/2, zh_male_1, zh_female_1, ja_male_1, ja_female_1) — a live
    # bug, not a design choice: every vallex job was trivially 100% one voice
    # when a real multi-voice catalogue was sitting right there unused.
    "vallex": _from_map(VALLEX_VOICE_MAP),
}

MODEL_VOICE_FETCHER: Dict[str, Callable] = {
    "elevenlabs": fetch_el_voices,
}

ELEVENLABS_VARIANTS: List[str] = list(ELEVENLABS_MODEL_MAP.keys())
# vallex removed: now that MODEL_VOICE_REGISTRY gives it real 0/1 gender labels
# via VALLEX_VOICE_MAP (see above), leaving it here would route its entire
# budget into the female bucket only (resolve_voices' female/male split below),
# silently zeroing every male-labeled voice.
GENDER_NEUTRAL_MODELS = {"chatterbox", "openai_tts", "hf_tts"}

# Adapters exempted from the voice-share cap below, with why. This is an audit
# trail (plan_from_transcripts.py stamps `voice_cap_exempt` on jobs for these),
# not a behavior switch — every one of these already has exactly one voice
# entry in MODEL_VOICE_REGISTRY, so _distribute_capped's single-voice
# degenerate case (100% to that one voice) already applies to them regardless.
VOICE_CAP_EXEMPT_ADAPTERS = {
    # Fixed pretrained speaker (Blizzard2013); no seed/reference-audio hook
    # exists in its inference API to vary identity at all.
    "capacitron",
    # Zero-shot voice-cloning capable (voice_cloning=1 in seed_registry.py), but
    # the adapter doesn't expose a reference-audio swap yet to actually realize
    # cap-satisfying variation. TODO: wire reference-audio rotation through
    # once the adapter supports it, then remove this exemption.
    "chatterbox",
    # Capability is per-underlying-HF-repo (dozens of different architectures),
    # not uniform across "hf_tts" as one adapter key — forcing a fake per-voice
    # split here would silently do nothing for most repos while looking like it
    # works. A seed-based pseudo-voice scheme for repos with stochastic
    # decoders is future work, not implemented now.
    "hf_tts",
    "openai_tts",
}

# Fraction of a model's per-cell budget any single voice may take. Env-
# overridable, same convention as validator.py's duration-floor constants.
MAX_VOICE_SHARE = float(os.getenv("MAX_VOICE_SHARE", "0.125"))


def _distribute_capped(
    n_total: int, voices: List[Dict], max_share: float = None, cap: int = None
) -> List[Tuple[str, int]]:
    """Spreads `n_total` samples across `voices`, but no single voice gets more
    than `max_share` of n_total (default MAX_VOICE_SHARE) — water-filling:
    even-split first, clamp anyone over the cap, then hand the resulting
    leftover to voices still under their cap.

    Degenerates to a plain 100%-to-one-voice split when there's only one
    voice — the cap is mathematically inapplicable with nothing to spread
    across, which is exactly the single-voice-model case (see
    VOICE_CAP_EXEMPT_ADAPTERS above).

    If the cap is infeasible for the given voice count (max_share < 1/len(voices),
    e.g. a 12.5% cap requested for only 3 voices), relaxes evenly across all
    voices for the unplaceable remainder rather than silently dropping samples
    — respecting the cap takes priority when possible, but never at the cost of
    losing budget.

    `cap` lets a caller pin the ceiling to something other than n_total*max_share
    — resolve_voices() below needs this: it calls _distribute_capped separately
    for the female and male sub-lists, but "no voice over 10-15% of the MODEL's
    data" means the cap must be a share of the model's combined female+male
    budget, not of each gender sub-list's own (possibly much smaller) total.
    """
    if not voices or n_total <= 0:
        return []
    if len(voices) == 1:
        return [(voices[0]["name"], n_total)]
    share = MAX_VOICE_SHARE if max_share is None else max_share
    n = len(voices)
    if cap is None:
        cap = max(1, int(n_total * share))
    names = [v["name"] for v in voices]
    base, rem = divmod(n_total, n)
    counts = {name: min(base + (1 if i < rem else 0), cap) for i, name in enumerate(names)}
    leftover = n_total - sum(counts.values())

    i = 0
    stall = 0
    while leftover > 0 and stall <= n:
        name = names[i % n]
        if counts[name] < cap:
            counts[name] += 1
            leftover -= 1
            stall = 0
        else:
            stall += 1
        i += 1

    if leftover > 0:  # cap infeasible for this n_total/voice-count combo
        i = 0
        while leftover > 0:
            counts[names[i % n]] += 1
            leftover -= 1
            i += 1

    return [(name, c) for name, c in counts.items() if c > 0]


def cap_voice_catalogue(
    voices: List[Dict], used: Optional[Set[str]], max_distinct: Optional[int]
) -> List[Dict]:
    """B1/B5's distinct-voice-count cap: restrict `voices` to at most
    `max_distinct` entries, preferring already-`used` voices first (so a
    source that already has history on some voices doesn't lose it once the
    cap is reached) and filling any remaining slots with not-yet-used voices
    in catalogue order.

    `max_distinct` None, or `voices` already at/under the cap -> `voices`
    unchanged — uncapped is the default; this is a maximum, not a target."""
    if max_distinct is None or len(voices) <= max_distinct:
        return voices
    used = used or set()
    used_first = [v for v in voices if v["name"] in used]
    rest = [v for v in voices if v["name"] not in used]
    return (used_first + rest)[:max_distinct]


def resolve_voices(
    model: str,
    female_samples: int,
    male_samples: int,
    api_key: str = None,
    *,
    max_distinct_voices: Optional[int] = None,
    used_voices: Optional[Set[str]] = None,
) -> Tuple[Dict, List[Tuple[str, int]]]:
    """Returns (voice_registry, voice_plan). voice_plan is [(voice_name, sample_count), ...].

    `max_distinct_voices`/`used_voices` are B1's (or B5's, for voice-cloning
    models) distinct-voice-count cap — both default to None/uncapped, so an
    omitted cap reproduces today's behavior exactly (see cap_voice_catalogue).
    """

    def _split(voices):
        reg = {v["name"]: v for v in voices}
        female = [v for v in voices if v["voice_type"] in (0, -1)]
        male = [v for v in voices if v["voice_type"] == 1]
        return reg, female, male

    if model in MODEL_VOICE_FETCHER and api_key:
        try:
            f, m = MODEL_VOICE_FETCHER[model](api_key, english_only=True)
            capped = cap_voice_catalogue(f + m, used_voices, max_distinct_voices)
            reg = {v["name"]: v for v in capped}
            female_voices = [v for v in capped if v["voice_type"] in (0, -1)]
            male_voices = [v for v in capped if v["voice_type"] == 1]
        except Exception:
            # No live key / network issue at plan time — fall back to the static map
            # rather than blocking job planning on an API call.
            capped = cap_voice_catalogue(MODEL_VOICE_REGISTRY[model], used_voices, max_distinct_voices)
            reg, female_voices, male_voices = _split(capped)
    elif model in MODEL_VOICE_REGISTRY:
        capped = cap_voice_catalogue(MODEL_VOICE_REGISTRY[model], used_voices, max_distinct_voices)
        reg, female_voices, male_voices = _split(capped)
    else:
        raise ValueError(f"{model}: no voice config — add to MODEL_VOICE_REGISTRY")

    # Cap is a share of the MODEL's combined budget, not of each gender
    # sub-list's own (possibly much smaller) total — see _distribute_capped's
    # `cap` param docstring. NOTE known limitation, not silently hidden: if a
    # model's voice catalogue is itself gender-lopsided (e.g. far fewer
    # male-labeled voices than female), that smaller gender bucket can still
    # exceed the cap in practice, since resolve_voices splits budget by gender
    # BEFORE distribution and _distribute_capped's infeasible-cap fallback
    # (see its own docstring) relaxes evenly within that bucket rather than
    # drop samples. Fully closing that gap would mean redesigning the
    # existing (older, separate) gender-balancing split itself, which is out
    # of scope for adding a voice-share cap on top of it.
    combined_total = female_samples + male_samples
    cap = max(1, int(combined_total * MAX_VOICE_SHARE)) if combined_total > 0 else None
    plan = (
        _distribute_capped(female_samples, female_voices, cap=cap)
        + _distribute_capped(male_samples, male_voices, cap=cap)
    )
    return reg, [(v, n) for v, n in plan if n > 0]


def assign_voices_to_transcripts(
    transcript_ids: Sequence[str], voice_plan: List[Tuple[str, int]]
) -> List[Tuple[str, str]]:
    """Pairs transcripts with voices per the plan's proportions. Replaces the old
    corpus-offset scheduling (build_schedule) now that transcripts come from the
    registry instead of raw corpus line numbers.

    Returns [(transcript_id, voice_name), ...], truncated/redistributed to fit however
    many transcript_ids are actually available.
    """
    n_available = len(transcript_ids)
    total_in_plan = sum(n for _, n in voice_plan)
    if total_in_plan == 0:
        return []

    redistributed: List[Tuple[str, int]] = []
    allocated = 0
    for i, (voice, count) in enumerate(voice_plan):
        if i == len(voice_plan) - 1:
            new_count = n_available - allocated
        else:
            new_count = round((count / total_in_plan) * n_available)
        allocated += new_count
        redistributed.append((voice, max(new_count, 0)))

    pairs: List[Tuple[str, str]] = []
    cursor = 0
    for voice, count in redistributed:
        for transcript_id in transcript_ids[cursor:cursor + count]:
            pairs.append((transcript_id, voice))
        cursor += count
    return pairs
