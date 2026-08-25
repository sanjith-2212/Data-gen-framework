"""Speed-distribution planning: which adapters can actually vary synthesis
speed, and what speed to request when they can.

Confirmed via a full repo audit before this module existed: 0 of 139,437 scanned
`generation_config` JSON blobs mentioned speed/wpm, and exactly one hardcoded
`speed: 1.0` existed anywhere (c_models.py, sent to every OpenAI-compatible/
Kokoro-style call regardless of job). This module is the first place speed is
actually planned per job.

Per-adapter capability, audited concretely rather than assumed:
  - kokoro, openai_tts: real speed parameters exist in their HTTP APIs (see
    c_models.py's OpenAICompatibleTTS.generate) — SPEED_CAPABLE_ADAPTERS.
  - elevenlabs: no WPM-style parameter (voice_settings stability/style instead).
  - deepgram: Aura-2 REST endpoint has no documented speed parameter.
  - bark/vallex/chatterbox/capacitron (os_models.py): none of their generate()
    signatures take a rate argument.
  - hf_tts: capability is per-underlying-HF-repo (dozens of architectures), not
    uniform across the one adapter key — forcing a fake parameter here would
    silently do nothing for most repos while looking like it works. Deliberately
    NOT in SPEED_CAPABLE_ADAPTERS; a phase-2 per-repo audit is future work.

For capable adapters, `plan_from_transcripts.py` only sets
generation_config["requested_speed"] at all — the key is omitted entirely for
incapable adapters, never defaulted to 1.0, so it's unambiguous downstream
whether speed was ever actually requested for a given job.

This module defines no classes.
"""
from __future__ import annotations

from typing import Optional, Tuple

from stable_hash import stable_unit_interval

SPEED_CAPABLE_ADAPTERS = {"kokoro", "openai_tts"}

# Target speed histogram from the data-balance spec, mapped to synthesis-speed
# multipliers. Buckets ordered slow->fast; cumulative fractions used for
# sampling below.
SPEED_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("slow", 0.15, 0.75),
    ("normal_slow", 0.20, 0.90),
    ("normal", 0.40, 1.00),
    ("normal_fast", 0.20, 1.15),
    ("fast", 0.05, 1.30),
)


def sample_requested_speed(seed: str) -> float:
    """Deterministic speed multiplier for a given seed, drawn from
    SPEED_BUCKETS' target histogram.

    Must be a pure function of `seed`, not random.random() — registry.make_job_id
    hashes generation_config (which requested_speed lands in) into the job_id,
    so a non-deterministic value here would mint a different job_id every time
    the same cell gets replanned, duplicating work instead of resuming it. Callers
    should pass a seed built from (transcript_id, source_id) so the same
    transcript+model pairing always gets the same requested speed, replan after
    replan.
    """
    roll = stable_unit_interval(seed)
    cumulative = 0.0
    for _, fraction, multiplier in SPEED_BUCKETS:
        cumulative += fraction
        if roll < cumulative:
            return multiplier
    return SPEED_BUCKETS[-1][2]


def resolve_speed_plan(
    seed: str,
    max_speeds: Optional[int] = None,
    variation_share: Optional[float] = None,
) -> float:
    """Like sample_requested_speed, but respects B3's per-model-class
    speed-variety cap (distinct non-1.0x multipliers, config's max_speeds) and
    "limited portion" requirement (variation_share caps how much of a
    source's total volume ever deviates from 1.0x at all — see
    config/combination_caps.json's speed_variation_share).

    Both None (no combination_caps.json entry, or an adapter this cap doesn't
    apply to) reproduces sample_requested_speed()'s original 5-bucket/60%-
    varied histogram exactly — this ships dormant-safe on top of the existing
    function rather than replacing it.

    Still a pure function of `seed` for the same reason as
    sample_requested_speed: registry.make_job_id hashes generation_config
    (which requested_speed lands in), so a non-deterministic value here would
    mint a new job_id every replan instead of resuming existing work.
    """
    if max_speeds is None and variation_share is None:
        return sample_requested_speed(seed)
    share = 0.30 if variation_share is None else max(0.0, min(1.0, variation_share))
    non_normal = [b for b in SPEED_BUCKETS if b[0] != "normal"]
    if max_speeds is not None:
        keep_n = max(0, int(max_speeds) - 1)
        non_normal = sorted(non_normal, key=lambda b: -b[1])[:keep_n]
    variety_total = sum(b[1] for b in non_normal)
    if variety_total > 0:
        buckets = [("normal", 1.0 - share, 1.0)]
        buckets += [(name, share * (fraction / variety_total), mult) for name, fraction, mult in non_normal]
    else:
        buckets = [("normal", 1.0, 1.0)]
    roll = stable_unit_interval(seed)
    cumulative = 0.0
    for _, fraction, multiplier in buckets:
        cumulative += fraction
        if roll < cumulative:
            return multiplier
    return buckets[-1][2]
