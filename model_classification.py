"""Commercial vs. open-source model classification, by adapter_key.

No existing field reliably distinguishes these — `hosting` encodes deployment
topology, not business model (Kokoro is open-weight but hosted via a local
HTTP server, same `hosting="api"` as ElevenLabs; every bonafide real-corpus
source is ALSO `hosting="api"` since it streams via the HF `datasets` API).
`license_name`/`commercial_use_ok` don't disambiguate either (Bark is
MIT-licensed and commercial_use_ok=True, same as ElevenLabs).

Classifying by adapter_key instead auto-classifies every future HF-Hub-
discovered source with zero config maintenance — they all share
adapter_key="hf_tts" regardless of which specific repo they wrap.

This module defines no classes.
"""
from __future__ import annotations

from typing import Optional

COMMERCIAL_ADAPTERS = {"elevenlabs", "deepgram", "openai_tts"}
OPEN_SOURCE_ADAPTERS = {"kokoro", "bark", "vallex", "chatterbox", "capacitron", "hf_tts"}


def resolve_model_class(source_row) -> Optional[str]:
    """'commercial' | 'open_source' | None (non-TTS/transient adapters, e.g.
    ingest_manifest/pending_adapter/real-corpus sources — never capped, never
    excluded by anything in combination_planning.py)."""
    adapter_key = str(source_row["adapter_key"] or "")
    if adapter_key in COMMERCIAL_ADAPTERS:
        return "commercial"
    if adapter_key in OPEN_SOURCE_ADAPTERS:
        return "open_source"
    return None


# Substring -> architecture-family label, keyed against a source's `name`
# (the HF org/model repo id) or `source_url`. Modeled exactly on
# discover_models.py's KNOWN_HF_ADAPTERS pattern (same style of curated
# substring table, same reasoning: Hub naming conventions already cluster
# checkpoints of the same underlying architecture under recognizable
# substrings — confirmed against the live registry: e.g. 9 different Kokoro
# repos, 7 MOSS-TTS variants, 7 Qwen3-TTS variants, all clearly one family
# each despite being separate `source_id` rows). Order matters only in that
# more specific markers should be checked before shorter/looser ones if they
# could otherwise collide — none currently do.
ARCHITECTURE_FAMILY_MARKERS: tuple[tuple[str, str], ...] = (
    ("kokoro", "kokoro"),
    ("f5-tts", "f5_tts"),
    ("e2-tts", "e2_tts"),
    ("moss-tts", "moss_tts"),
    ("qwen3-tts", "qwen3_tts"),
    ("vibevoice", "vibevoice"),
    ("mms-tts", "mms_tts"),
    ("parler-tts", "parler_tts"),
    ("parler_tts", "parler_tts"),
    ("melotts", "melotts"),
    ("csm-", "csm"),
    ("/csm", "csm"),
    ("orpheus", "orpheus"),
    ("zonos", "zonos"),
    ("higgs-audio", "higgs_audio"),
    ("higgs-tts", "higgs_audio"),
    ("speecht5", "speecht5"),
    ("vits", "vits"),
    ("xtts", "xtts"),
    ("seamless-m4t", "seamless_m4t"),
    ("vieneu-tts", "vieneu_tts"),
    ("neutts", "neutts"),
    ("svara-tts", "svara_tts"),
)

# Hand-wired adapters each ARE their own architecture 1:1 — no substring
# matching needed, the adapter_key itself is the family. Deliberately
# excludes "hf_tts" (dozens of different underlying architectures share that
# one adapter key) and "capacitron"/"chatterbox"/"vallex" only as a matter of
# not having a marker collision risk, not because they're excluded from this
# convention — they fall through to the same adapter_key-as-family default
# below regardless.
_SINGLE_ARCHITECTURE_ADAPTERS = {"bark", "chatterbox", "vallex", "capacitron", "elevenlabs", "deepgram"}


def classify_architecture_family(source_row) -> Optional[str]:
    """Best-effort architecture-family label from a source's name/source_url,
    for architecture-aware budget weighting (allocation_planning.py). Returns
    None (unclassified, treated as neutral — never excluded) rather than
    guessing when nothing matches; hf_tts_solver's resolve-time refinement
    (registry.set_source_architecture_family) can fill the gap later for
    genuinely novel models this substring table doesn't yet cover."""
    adapter_key = str(source_row["adapter_key"] or "")
    blob = " ".join(
        str(source_row[key] or "") for key in ("name", "source_url", "source_id")
    ).lower()
    for marker, family in ARCHITECTURE_FAMILY_MARKERS:
        if marker in blob:
            return family
    if adapter_key and adapter_key != "hf_tts":
        return adapter_key
    return None
