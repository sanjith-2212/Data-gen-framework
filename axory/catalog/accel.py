"""Which models can actually be served by vLLM or SGLang, and why the rest cannot.

The allocation workbook recommends vLLM for 16 rows and SGLang for 8. That
recommendation is about the *backbone* — most of these models have a
transformer language model somewhere inside them — but `runners.accelerated`
can only serve one specific shape: a plain decoder-only LM whose audio codes
live in a contiguous block of its own text vocabulary, followed by a neural
codec with a `decode()` that turns those codes straight into samples. Feed it
anything else and it produces confident noise, which is worse than being slow.

So a model reaches the fast path only when someone has read its config, its
tokenizer and its reference inference script, and written down the layout here.
`ACCEL` holds those. `NO_DESCRIPTOR` holds the reason for every other row the
sheet marked accelerated, so the run report can say *why* a model is on the
generic path instead of leaving a silent gap. Both are checked against the
catalog by a test, so a row cannot quietly fall out of either.

The audit behind the current contents, from each repo's `config.json`,
`tokenizer_config.json` and (where published) its own vLLM example:

  * Maya1 is `LlamaForCausalLM` with 28 672 = 7 x 4 096 SNAC codes starting at
    128266 — exactly the shape the backend implements, and the repo ships
    `vllm_streaming_inference.py` confirming the frame packing. Descriptor
    below is transcribed from it.
  * MOSS-TTSD, Higgs-Audio-V2, Qwen3-TTS, Dots-TTS, Kimi-Audio, MiMo-Audio,
    Step-Audio-EditX and Voxtral declare custom `model_type`s. vLLM and SGLang
    dispatch on `model_type`, so they refuse to load these at all without an
    upstream plugin; there is no descriptor that would change that.
  * SoulX / SoulX-Podcast *are* plain `Qwen3ForCausalLM`, but their 6 561
    single-codebook FSQ tokens are decoded by a flow-matching model plus a HiFT
    vocoder (`flow.pt`, `hift.pt` in the repo), not by a codec `decode()`. Same
    for CosyVoice 2 and 3, which share that decoder stack.
  * The gated repos cannot be inspected at all until access is granted, so
    guessing their layout would be inventing one.

Every model without a descriptor still runs — through the solver, many
instances at a time, which is where the non-LM models get their throughput
anyway. Nothing here blocks generation; it only decides who gets a second
speedup on top.

Global variables:
    ACCEL: slug -> accel descriptor, for models verified to fit the backend.
    NO_DESCRIPTOR: slug -> why the sheet's recommendation cannot be honoured.
"""
from __future__ import annotations

from typing import Iterable

from axory.logging_setup import get_logger

log = get_logger("axory.catalog.accel")


ACCEL: dict[str, dict] = {
    # Transcribed from maya-research/maya1's own vllm_streaming_inference.py.
    # CODE_TOKEN_OFFSET 128266, SNAC_MAX_ID 156937 = 128266 + 7*4096 - 1, and
    # the 7-slot frame unpacks to SNAC's three levels as [0], [1,4],
    # [2,3,5,6] — which is the packing `AcceleratedBackend._decode` already
    # implements, so only the numbers live here.
    "Maya1": {
        "codec_kind": "snac",
        "codec_repo": "hubertsiuzdak/snac_24khz",
        "sample_rate": 24000,
        "token_offset": 128266,
        "codebook_size": 4096,
        "codebooks": 7,
        # Stop on the end-of-speech token, not on the LM's text EOS: the model
        # emits 128258 when the utterance is finished and keeping going past it
        # appends a second, unrelated utterance.
        "stop_token_ids": [128258],
        "max_model_len": 8192,
        # 11 s at SNAC's ~12.5 ms frame is ~6 200 tokens; the repo's own default
        # of 2 000 truncates anything past ~3.5 s, which is under our mean clip.
        "max_tokens": 7000,
        # Maya1 is prompted through its chat template with the voice
        # description embedded in the user turn, so a plain format string
        # cannot express it.
        "chat_template": True,
        "prompt_template": '<description="{voice}"> {text}',
        "default_voice": (
            "Realistic male voice in the 30s age with a american accent. "
            "Normal pitch, warm timbre, conversational pacing, neutral tone "
            "delivery at med intensity."
        ),
        # The repo recommends 0.4; higher wanders off the codebook and produces
        # the metallic warble that the audio validator then rejects.
        "temperature": 0.4,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "max_batch": 32,
    },
}


_CUSTOM_ARCH = (
    "declares a custom model_type that {engine} cannot load without an "
    "upstream plugin"
)
_FLOW_DECODER = (
    "plain causal LM, but its speech tokens are decoded by a flow-matching "
    "model plus a HiFT vocoder rather than a codec decode()"
)
_GATED = "repo is gated; layout cannot be verified until access is granted"

NO_DESCRIPTOR: dict[str, str] = {
    "MOSS-TTS-Delay": _CUSTOM_ARCH.format(engine="SGLang") + " (moss_ttsd)",
    "MOSS-TTS-Local": _CUSTOM_ARCH.format(engine="SGLang") + " (moss_ttsd)",
    "MOSS-TTS-Nano": _CUSTOM_ARCH.format(engine="vLLM") + " (moss_ttsd)",
    "Higgs-Audio-V2": _CUSTOM_ARCH.format(engine="SGLang") + " (higgs_audio_v2)",
    "Qwen3-TTS-1.7B": _CUSTOM_ARCH.format(engine="SGLang") + " (qwen3_tts)",
    "Qwen3-TTS-0.6B": _CUSTOM_ARCH.format(engine="SGLang") + " (qwen3_tts)",
    "Dots-TTS": _CUSTOM_ARCH.format(engine="vLLM") + " (dots_tts)",
    "Kimi-Audio": _CUSTOM_ARCH.format(engine="vLLM") + " (MoonshotKimiaForCausalLM)",
    "Kimi-Audio-7B-Instruct": _CUSTOM_ARCH.format(engine="vLLM")
    + " (MoonshotKimiaForCausalLM)",
    "MiMo-Audio": _CUSTOM_ARCH.format(engine="vLLM") + " (MiMoAudioModel)",
    "Step-Audio-EditX": _CUSTOM_ARCH.format(engine="vLLM") + " (Step1ForCausalLM)",
    "Voxtral-TTS": _CUSTOM_ARCH.format(engine="vLLM") + " (voxtral)",
    "SoulX": _FLOW_DECODER,
    "SoulX-Podcast": _FLOW_DECODER,
    "CosyVoice2": _FLOW_DECODER,
    "CosyVoice3": _FLOW_DECODER,
    "VoxCPM-VoxCPM2": "diffusion/local-encoder pipeline, no flat audio-token vocabulary",
    "Zonos": "hybrid SSM backbone with a DAC head driven by its own runtime",
    "IndexTTS2": "repo publishes no config.json; loaded through its own runtime",
    "Fish-Audio-S2-Pro": _GATED,
    "Fish-OpenAudio-S1-mini": _GATED,
    "Orpheus-TTS": _GATED,
    "Sesame-CSM-1B": _GATED,
}


def descriptor_for(slug: str) -> dict | None:
    """The accel descriptor for a slug, or None if it has no verified layout."""
    found = ACCEL.get(slug)
    return dict(found) if found else None


def reason_for(slug: str) -> str:
    """Why `slug` has no descriptor. Empty when it has one, or was never asked."""
    return "" if slug in ACCEL else NO_DESCRIPTOR.get(slug, "")


def apply(entries: Iterable[dict]) -> int:
    """Attach descriptors to catalog entries in place; return how many landed.

    Merged at catalog-load time rather than written into
    `catalog_resolved.json`, because that file is regenerated from the Hub and
    would drop hand-verified layouts every time it was refreshed.
    """
    attached = 0
    for entry in entries:
        slug = str(entry.get("slug", ""))
        descriptor = descriptor_for(slug)
        if descriptor is not None:
            entry["accel"] = descriptor
            attached += 1
        elif slug in NO_DESCRIPTOR:
            entry["accel_blocked"] = NO_DESCRIPTOR[slug]
    if attached:
        log.debug("attached %d accel descriptor(s) to the catalog", attached)
    return attached
