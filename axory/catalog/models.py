"""Candidate source registry for all 84 models in the allocation workbook.

This is the *input* to the research pass, not its conclusion. Each entry lists
one or more candidate Hugging Face repositories and a set of search terms; the
resolver (`axory.catalog.resolve`) probes the Hub API for each candidate, falls
back to a Hub search on the terms, and writes the verified result to
`config_v1/catalog_resolved.json`. Nothing downstream reads this file directly —
it reads the resolved output — so a wrong guess here costs a probe, not a
corrupt dataset.

Why candidates rather than a single ID: several workbook rows name a *family*
("MOSS-TTS Delay", "MOSS-TTS Nano") whose members share one Hub repo with
different inference modes, and several name projects whose weights moved after
publication (VibeVoice was withdrawn from `microsoft/` and survives in community
mirrors). Listing alternatives lets the resolver pick whichever still exists
instead of failing the row.

`languages` holds the *documented* language codes, restricted to the 40 the
corpus pipeline covers, and is what implements the operator's rule 9 — use each
model's real supported languages, not the workbook's rank-order guess. Where a
row's documented set is genuinely unknown until the resolver reads the model
card, the tuple is empty and the workbook default stands.

`voice` is how a speaker is selected:
    clone   — needs a reference audio clip (drives reference-speaker sourcing)
    preset  — has built-in named voices
    single  — one fixed voice
    prompt  — voice described in text (Parler-style)

Global variables:
    MODELS: name -> ModelSource, keyed by the workbook's exact model name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class ModelSource:
    """Everything known about where a model's weights live and how to drive it."""

    name: str
    candidates: tuple[str, ...] = ()
    search_terms: tuple[str, ...] = ()
    engine: str = "transformers"
    voice: str = "clone"
    # True for the prompt-continuation cloners — Dia, F5-TTS, MOSS-TTSD, MARS5,
    # CosyVoice's zero-shot path. They are trained to carry on from the prompt
    # clip, so without being told what the prompt says they cannot tell which
    # part of what they hear is already spoken, and the output truncates rather
    # than degrading. Setting this restricts the model to reference clips whose
    # transcript the MLAAD manifests carry, and skips the languages that have
    # none. See `axory.refspeakers`.
    needs_ref_text: bool = False
    languages: tuple[str, ...] = ()
    note: str = ""
    # Some rows are variants of a shared checkpoint; the runner uses this to
    # avoid downloading the same multi-GB repo once per row.
    shares_weights_with: Optional[str] = None
    # Set to a reason when the repo is public and the weights are real, but the
    # row still cannot produce audio here: either the model cannot be driven
    # from what this pipeline has (a scraped prose transcript and a speech
    # reference clip), or it does not fit this host's disk and VRAM. Both differ
    # from "the repo is gone" (rule 8's `not_found`) and from "we lack the
    # licence" (rule 14's `gated`), and neither is fixed by retrying or by being
    # granted access — so the resolver reports these under their own status and
    # never probes the Hub for the row. The string is the report line the
    # operator reads, so it says which constraint binds and by how much.
    unsupported: str = ""


def _m(name: str, **kwargs) -> tuple[str, ModelSource]:
    return name, ModelSource(name=name, **kwargs)


MODELS: dict[str, ModelSource] = dict([
    _m("MOSS-TTS Delay",
       candidates=("fnlp/MOSS-TTSD-v0.5", "fnlp/MOSS-TTSD-v0"),
       search_terms=("MOSS-TTSD", "MOSS TTS OpenMOSS"),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="OpenMOSS MOSS-TTSD; 'Delay' = delayed-pattern codec head. A "
            "dialogue model: the prompt is `[S1]...[S2]...` and cloning needs "
            "`prompt_text` alongside `prompt_audio`"),
    _m("VibeVoice 7B",
       candidates=("aoi-ot/VibeVoice-Large", "microsoft/VibeVoice-Large",
                   "WestZhang/VibeVoice-Large-pt"),
       search_terms=("VibeVoice Large", "VibeVoice 7B"),
       engine="transformers", voice="clone", languages=("en", "zh"),
       note="withdrawn from microsoft/; community mirrors carry the weights"),
    _m("Moshi / Kyutai",
       candidates=("kyutai/tts-1.6b-en_fr",),
       search_terms=("Kyutai TTS", "Moshi kyutai", "moshiko"),
       engine="moshi", voice="preset", languages=("en", "fr"),
       note="moshiko/moshika are full-duplex dialogue models with no "
            "text-to-speech entry point at all — they consume a user's audio "
            "stream and answer in their own voice, and nothing in the "
            "checkpoint takes a script. The sheet's row is served by Kyutai's "
            "actual TTS release, which is the same Moshi architecture (Mimi "
            "codec, hierarchical transformer, 12.5 Hz frames) with a text "
            "input, so it is the model the row was asking for. Voices are "
            "pre-computed conditioning embeddings from kyutai/tts-voices, "
            "which is why this is 'preset' rather than 'clone'"),
    _m("VITA-Audio",
       candidates=("VITA-MLLM/VITA-Audio-Boost", "VITA-MLLM/VITA-Audio-Plus-Vanilla"),
       search_terms=("VITA-Audio",),
       engine="transformers", voice="clone", languages=("zh", "en"),
       note="Boost ahead of Plus-Vanilla: both are the same Qwen2.5-7B backbone "
            "with the same MTP audio head, but Boost tokenises input speech "
            "discretely (glm4voice), which is what the cloning prompt needs. "
            "Neither repo ships a vocoder — the speech tokens are decoded by "
            "THUDM/glm-4-voice-decoder, and the prompt clip is encoded by "
            "THUDM/glm-4-voice-tokenizer"),
    _m("Fish Audio S2 Pro",
       candidates=("fishaudio/s2-pro", "fishaudio/openaudio-s1-mini"),
       search_terms=("fish audio s2", "openaudio s2", "fish-speech"),
       engine="fish", voice="clone", needs_ref_text=True,
       languages=("en", "zh", "ja", "ko", "de", "fr", "es", "it", "pt", "pl",
                  "nl", "ru", "ar", "hi", "bn", "ta", "te", "ur", "sv", "tr",
                  "da", "fi", "hu", "cs", "el", "he", "id", "ro", "th", "uk",
                  "vi", "sw", "fa", "kn", "ml", "mr", "my", "no", "pa", "gu"),
       note="S2 Pro was API-only when the sheet was written; the weights are "
            "now public at fishaudio/s2-pro, a different and larger checkpoint "
            "than OpenAudio S1-mini (36 layers at dim 2560 against 28 at 1024). "
            "Both rows resolved onto s1-mini until that landed. NON-COMMERCIAL: "
            "Fish Audio Research License. `ServeReferenceAudio` carries the "
            "prompt transcript alongside the audio, hence needs_ref_text"),
    _m("LLaSA",
       candidates=("HKUSTAudio/Llasa-3B", "HKUST-Audio/Llasa-3B", "HKUSTAudio/Llasa-1B"),
       search_terms=("Llasa TTS", "LLaSA 3B TTS"),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en")),
    _m("Higgs Audio V2",
       candidates=("bosonai/higgs-audio-v2-generation-3B-base",),
       search_terms=("higgs audio v2",),
       engine="higgs", voice="clone", languages=("en", "zh", "ko", "de", "es")),
    _m("Orpheus TTS",
       candidates=("canopylabs/orpheus-3b-0.1-ft", "canopylabs/orpheus-tts-0.1-finetune-prod"),
       search_terms=("orpheus tts canopylabs",),
       engine="transformers", voice="preset",
       languages=("en",),
       note="ENGLISH ONLY. `orpheus-3b-0.1-ft` is the English finetune and its "
            "card is `language: - en`; the multilingual work is a separate "
            "research collection of per-language checkpoints with their own "
            "voice names, so the sheet's eight-language list belongs to the "
            "family, not to this repo. Driven through transformers rather than "
            "vLLM: the `orpheus-speech` package is a streaming wrapper around "
            "AsyncLLMEngine that re-decodes overlapping SNAC windows and drops "
            "the head of the utterance, which is wrong for a dataset"),
    _m("Step-Audio-TTS",
       candidates=("stepfun-ai/Step-Audio-TTS-3B", "stepfun-ai/Step-Audio-TTS-3B-Int4"),
       search_terms=("Step-Audio-TTS",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en", "ja")),
    _m("Parler-TTS Large",
       candidates=("parler-tts/parler-tts-large-v1", "parler-tts/parler-tts-mini-v1"),
       search_terms=("parler-tts large",),
       engine="parler", voice="prompt", languages=("en",),
       note="hand-written recipe: `model_type: parler_tts` is not a transformers "
            "architecture, and the `parler-tts` package that provides it pins "
            "`transformers<=4.46.1`, so it needs its own venv. `voice=\"prompt\"` "
            "is literal — the speaker is described in English prose in a second "
            "prompt, and the recipe picks one of the 34 documented names per clip"),
    _m("Qwen3-TTS 1.7B",
       candidates=("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                   "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
       search_terms=("Qwen3-TTS 1.7B", "Qwen3-TTS"),
       engine="transformers", voice="clone",
       languages=("zh", "en", "de", "it", "pt", "es", "ja", "ko", "fr", "ru"),
       note="open weights are the 12Hz codec line; CustomVoice takes a reference clip"),
    _m("MOSS-TTS Local",
       candidates=("fnlp/MOSS-TTSD-v0.5",), search_terms=("MOSS-TTSD",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"), shares_weights_with="MOSS-TTS Delay"),
    _m("Dia",
       candidates=("nari-labs/Dia-1.6B", "nari-labs/Dia-1.6B-0626"),
       search_terms=("nari labs Dia 1.6B",),
       engine="dia", voice="clone", needs_ref_text=True, languages=("en",),
       note="clones only when given the reference clip's transcript — without "
            "one it truncates to a second or two. The MLAAD pretrain-real "
            "manifests carry transcripts for en, so it clones; the recipe "
            "falls back to a random voice per call if a clip arrives without "
            "one"),
    _m("IndexTTS2",
       candidates=("IndexTeam/IndexTTS-2", "IndexTeam/IndexTTS-1.5"),
       search_terms=("IndexTTS2", "IndexTeam IndexTTS"),
       engine="indextts", voice="clone", languages=("zh", "en")),
    _m("FireRedTTS-2",
       candidates=("FireRedTeam/FireRedTTS2", "FireRedTeam/FireRedTTS-2"),
       search_terms=("FireRedTTS2",),
       engine="transformers", voice="clone", needs_ref_text=True,
       # The README's own list; French, German and Russian were missing here.
       languages=("zh", "en", "ja", "ko", "fr", "de", "ru"),
       note="generate_monologue asserts prompt_text is not None whenever a "
            "reference clip is given, and prepends it to the target line"),
    _m("GLM-TTS / GLM-TTS-RL",
       candidates=("zai-org/GLM-TTS", "THUDM/glm-tts", "zai-org/GLM-4-Voice-9b"),
       search_terms=("GLM-TTS", "GLM-4-Voice"),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="the prompt is the reference clip's tokens *and* its transcript — "
            "upstream tokenises `prompt_text` into the LM cache before the "
            "target line, and an empty one makes the model mumble"),
    _m("VibeVoice 1.5B",
       candidates=("microsoft/VibeVoice-1.5B", "aoi-ot/VibeVoice-1.5B"),
       search_terms=("VibeVoice 1.5B",),
       engine="transformers", voice="clone", languages=("en", "zh")),
    _m("Sesame CSM-1B",
       candidates=("sesame/csm-1b",), search_terms=("sesame csm-1b",),
       engine="csm", voice="clone", languages=("en",)),
    _m("MetaVoice-1B",
       candidates=("metavoiceio/metavoice-1B-v0.1",), search_terms=("metavoice 1B",),
       engine="metavoice", voice="clone", languages=("en",)),
    _m("MOSS-TTS Nano",
       candidates=("fnlp/MOSS-TTSD-v0.5",), search_terms=("MOSS-TTSD nano",),
       engine="vllm", voice="clone", needs_ref_text=True,
       languages=("zh", "en"), shares_weights_with="MOSS-TTS Delay"),
    _m("Qwen3-TTS 0.6B",
       candidates=("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                   "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
       search_terms=("Qwen3-TTS 0.6B",),
       engine="transformers", voice="clone",
       languages=("zh", "en", "de", "it", "pt", "es", "ja", "ko", "fr", "ru")),
    _m("CosyVoice3",
       candidates=("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "FunAudioLLM/CosyVoice3-0.5B"),
       search_terms=("CosyVoice3",),
       engine="cosyvoice", voice="clone",
       languages=("zh", "en", "ja", "ko", "de", "fr", "es", "it", "ru")),
    _m("CosyVoice2",
       candidates=("FunAudioLLM/CosyVoice2-0.5B", "iic/CosyVoice2-0.5B"),
       search_terms=("CosyVoice2 0.5B",),
       engine="cosyvoice", voice="clone", languages=("zh", "en", "ja", "ko")),
    _m("Spark-TTS",
       candidates=("SparkAudio/Spark-TTS-0.5B",), search_terms=("Spark-TTS",),
       engine="sparktts", voice="clone", languages=("zh", "en")),
    _m("VoxCPM / VoxCPM2",
       candidates=("openbmb/VoxCPM-0.5B", "openbmb/VoxCPM2"),
       search_terms=("VoxCPM",),
       engine="voxcpm", voice="clone", languages=("zh", "en")),
    _m("FireRedTTS",
       candidates=("FireRedTeam/FireRedTTS", "fireredteam/FireRedTTS"),
       search_terms=("FireRedTTS",),
       engine="transformers", voice="clone", languages=("zh", "en")),
    _m("Fish / OpenAudio S1-mini",
       candidates=("fishaudio/openaudio-s1-mini",), search_terms=("openaudio s1 mini",),
       engine="fish", voice="clone", needs_ref_text=True,
       languages=("en", "zh", "ja", "ko", "de", "fr", "es", "it", "pt", "pl",
                  "nl", "ru", "ar"),
       note="NON-COMMERCIAL: CC-BY-NC-SA-4.0, and the Hub gate asks you to tick "
            "\"non-commercial use ONLY\". Needs the fish-speech checkout pinned "
            "to the last commit before the S2 rewrite — see the recipe"),
    _m("MegaTTS3",
       candidates=("ByteDance/MegaTTS3",), search_terms=("MegaTTS3",),
       engine="megatts", voice="clone", languages=("zh", "en"),
       note="'clone' only because the WaveVAE encoder comes from a community "
            "mirror; ByteDance published the decoder alone, and the official "
            "release can speak in exactly the two voices whose latents ship "
            "in the repo. The recipe documents the choice and can be switched "
            "back to the two-preset model with one constant"),
    _m("F5-TTS",
       candidates=("SWivid/F5-TTS", "SWivid/E2-TTS"),
       search_terms=("F5-TTS",),
       engine="f5", voice="clone", needs_ref_text=True, languages=("zh", "en"),
       note="a prompt-continuation model: without the reference transcript it "
            "runs Whisper on every new clip to recover one. community "
            "finetunes add fr/de/it/ja/es/ru/hi"),
    _m("CosyVoice 1",
       candidates=("FunAudioLLM/CosyVoice-300M", "iic/CosyVoice-300M"),
       search_terms=("CosyVoice 300M",),
       engine="cosyvoice", voice="clone", languages=("zh", "en", "ja", "ko")),
    _m("StyleTTS2",
       candidates=("yl4579/StyleTTS2-LibriTTS",),
       search_terms=("StyleTTS2",),
       engine="styletts2", voice="clone", languages=("en",),
       note="`voice=clone`, not preset: there is no speaker table, `ref_s` is "
            "a required input to the style diffusion sampler. The LJSpeech "
            "checkpoint is dropped as a candidate — it is single-speaker with "
            "a different config path, so the curated recipe cannot load it"),
    _m("Bark",
       candidates=("suno/bark", "suno/bark-small"), search_terms=("suno bark",),
       engine="bark", voice="preset",
       languages=("en", "zh", "fr", "de", "hi", "it", "ja", "ko", "pl", "pt",
                  "ru", "es", "tr")),
    _m("Kokoro",
       candidates=("hexgrad/Kokoro-82M",), search_terms=("Kokoro 82M",),
       engine="kokoro", voice="preset",
       languages=("en", "es", "fr", "hi", "it", "pt", "ja", "zh")),
    _m("OpenVoice V2",
       candidates=("myshell-ai/OpenVoiceV2", "myshell-ai/OpenVoice"),
       search_terms=("OpenVoice V2 myshell",),
       engine="openvoice", voice="clone",
       languages=("en", "es", "fr", "zh", "ja", "ko")),
    _m("GPT-SoVITS",
       candidates=("lj1995/GPT-SoVITS", "lj1995/GPT-SoVITS-v3", "lj1995/GPT-SoVITS-v4"),
       search_terms=("GPT-SoVITS",),
       engine="gptsovits", voice="clone", languages=("zh", "en", "ja", "ko")),
    _m("ChatTTS",
       candidates=("2Noise/ChatTTS",), search_terms=("ChatTTS",),
       engine="chattts", voice="preset", languages=("zh", "en")),
    _m("Chatterbox",
       candidates=("ResembleAI/chatterbox",), search_terms=("resemble chatterbox",),
       engine="chatterbox", voice="clone", languages=("en",)),
    _m("Chatterbox Multilingual",
       candidates=("ResembleAI/chatterbox",), search_terms=("chatterbox multilingual",),
       engine="chatterbox", voice="clone",
       # `en` is deliberately absent even though the multilingual checkpoint
       # speaks it. Both rows carry the same Hub id — there is no separate
       # multilingual repo — so the recipe can only tell them apart by the
       # language it is handed, and leaving `en` here would make this row
       # produce English through the monolingual model, duplicating the row
       # above instead of adding anything. `ms` is in the checkpoint's 23 but
       # not in our forty languages.
       languages=("ar", "da", "de", "el", "es", "fi", "fr", "he", "hi",
                  "it", "ja", "ko", "nl", "no", "pl", "pt", "ru", "sv", "sw",
                  "tr", "zh"),
       shares_weights_with="Chatterbox"),
    _m("Chatterbox Turbo",
       candidates=("ResembleAI/chatterbox-turbo", "ResembleAI/chatterbox"),
       search_terms=("chatterbox turbo",),
       engine="chatterbox", voice="clone", languages=("en",)),
    _m("Zonos",
       candidates=("Zyphra/Zonos-v0.1-transformer", "Zyphra/Zonos-v0.1-hybrid"),
       search_terms=("Zonos Zyphra",),
       engine="zonos", voice="clone", languages=("en", "ja", "zh", "fr", "de")),
    _m("MaskGCT",
       candidates=("amphion/MaskGCT",), search_terms=("MaskGCT amphion",),
       engine="maskgct", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="`text2semantic` phonemises the reference transcript and divides "
            "by its length to predict the target duration; without one it is "
            "a ZeroDivisionError"),
    _m("MARS5-TTS",
       candidates=("CAMB-AI/MARS5-TTS",), search_terms=("MARS5 TTS camb",),
       engine="mars5", voice="clone", needs_ref_text=True, languages=("en",),
       note="its deep clone mode takes `ref_transcript`; the shallow one is "
            "markedly worse"),
    _m("OuteTTS",
       candidates=("OuteAI/Llama-OuteTTS-1.0-1B", "OuteAI/OuteTTS-0.3-1B",
                   "OuteAI/OuteTTS-0.2-500M"),
       search_terms=("OuteTTS",),
       engine="outetts", voice="clone",
       languages=("en", "zh", "ja", "ko", "de", "fr", "es", "it", "nl", "pt",
                  "pl", "ar", "ru", "hu")),
    _m("MeloTTS",
       candidates=("myshell-ai/MeloTTS-English", "myshell-ai/MeloTTS-Chinese",
                   "myshell-ai/MeloTTS-Spanish", "myshell-ai/MeloTTS-French",
                   "myshell-ai/MeloTTS-Japanese", "myshell-ai/MeloTTS-Korean"),
       search_terms=("MeloTTS",),
       engine="melo", voice="preset",
       languages=("en", "es", "fr", "zh", "ja", "ko")),
    _m("Piper",
       candidates=("rhasspy/piper-voices",), search_terms=("piper voices rhasspy",),
       engine="piper", voice="preset",
       # The 50 distinct language codes in `rhasspy/piper-voices/voices.json`,
       # read off the repo rather than guessed. The guess had Estonian and
       # Lithuanian, which Piper has never shipped a voice for, and was missing
       # thirteen it has — including Japanese, Korean, Bengali and Urdu.
       languages=("ar", "bg", "bn", "ca", "cs", "cy", "da", "de", "el", "en",
                  "es", "eu", "fa", "fi", "fr", "he", "hi", "hu", "hy", "id",
                  "is", "it", "ja", "ka", "kk", "ko", "ku", "lb", "lv", "ml",
                  "mr", "ne", "nl", "no", "pl", "pt", "ro", "ru", "sk", "sl",
                  "sq", "sr", "sv", "sw", "te", "tr", "uk", "ur", "vi", "zh"),
       note="voice inventory is enumerated from the repo's voices.json at resolve time"),
    _m("Tortoise TTS",
       candidates=("jbetker/tortoise-tts-v2", "Manmay/tortoise-tts"),
       search_terms=("tortoise tts",),
       engine="tortoise", voice="preset", languages=("en",),
       note="both candidates are needed and neither is loaded through the Hub: "
            "the recipe takes upstream's `api_fast.py` path, which fetches by "
            "filename over plain HTTP from the `Manmay/tortoise-tts` mirror "
            "because that is the only place `hifidecoder.pth` exists. That path "
            "is one autoregressive sample straight into a HiFi-GAN decoder — no "
            "CLVP rerank and no diffusion — so it is two checkpoints and 1.8 GB "
            "rather than five and 4.9 GB, and it is the only version of "
            "Tortoise whose throughput fits 7.5 hours. Locked to "
            "transformers==4.31.0 and Python 3.10: "
            "`models/stream_generator.py` imports `SampleOutput`, which was "
            "deleted in 4.39, and it monkeypatches `PreTrainedModel.generate` "
            "at import. Voice diversity comes from the 30 built-in speakers "
            "(92 reference clips) in the checkout, hashed by clip text; "
            "`load_voice` is bypassed because it caches decoded clips by "
            "writing a .pth back into the git checkout"),
    _m("SpeechT5 TTS",
       candidates=("microsoft/speecht5_tts",), search_terms=("speecht5 tts",),
       engine="speecht5", voice="clone", languages=("en",)),
    _m("MMS-TTS",
       candidates=("facebook/mms-tts",), search_terms=("facebook mms-tts",),
       engine="mms", voice="single",
       languages=("en", "zh", "es", "hi", "ar", "fr", "bn", "pt", "ru", "ur",
                  "id", "de", "sw", "mr", "te", "tr", "ta", "vi", "ko", "it",
                  "fa", "gu", "pl", "uk", "kn", "ml", "th", "my", "nl", "pa",
                  "ro", "el", "cs", "hu", "sv", "he", "fi", "da"),
       note="per-language repos facebook/mms-tts-<iso639-3>"),
    _m("VALL-E X",
       candidates=("Plachta/VALL-E-X",), search_terms=("VALL-E-X",),
       engine="vallex", voice="clone", languages=("zh", "en", "ja"),
       needs_ref_text=True,
       note="the reference clip's transcript is not optional in practice: "
            "without one upstream loads Whisper-medium and transcribes, which "
            "is a 1.5 GB download and an ASR pass per reference in every "
            "worker. The `.txt` sidecar is used instead"),
    _m("NeuTTS Air / Nano",
       candidates=("neuphonic/neutts-air", "neuphonic/neutts-air-q4-gguf"),
       search_terms=("neutts air neuphonic",),
       engine="neutts", voice="clone", languages=("en",), needs_ref_text=True,
       note="`infer(text, ref_codes, ref_text)` has no default for the prompt "
            "transcript: the chat template puts it and the target text in one "
            "turn. English only — the German, French and Spanish variants are "
            "separate neutts-nano checkpoints, and the phonemizer language is "
            "derived from the backbone repo. Perth-watermarked, unavoidably"),
    _m("Pocket-TTS",
       candidates=("kyutai/pocket-tts", "kyutai/pocket-tts-without-voice-cloning"),
       search_terms=("Pocket-TTS", "PocketTTS small tts model"),
       engine="pocket", voice="clone",
       languages=("en", "fr", "de", "es", "it", "pt"),
       note="Kyutai on-device model; auto-accept gate on the Hub repo. The card "
            "says \"English only at the moment\" but package 3.0.2's "
            "`load_model` ships six separate configs and six sets of weights; "
            "the runtime builds each on first use"),
    _m("Irodori-TTS",
       candidates=("Aratako/Irodori-TTS-v4.1-Small", "Aratako/Irodori-TTS-v4-Small",
                   "Aratako/Irodori-TTS-600M-v3-VoiceDesign"),
       search_terms=("Irodori-TTS", "Irodori TTS japanese"),
       engine="irodori", voice="clone", languages=("ja",),
       note="v4.1-Small leads the candidates because v4-Small's own README "
            "says to prefer it (a fixed duration predictor). Rectified-flow "
            "DiT over 48 kHz DACVAE latents, driven from the GitHub checkout; "
            "the SilentCipher watermark upstream applies by default is off "
            "here, on upstream's own `ImportError` path"),
    _m("Supertonic / Supertone",
       candidates=("Supertone/supertonic-3", "Supertone/supertonic-2",
                   "Supertone/supertonic"),
       search_terms=("Supertonic TTS", "supertone tts on-device"),
       engine="onnx", voice="preset",
       # `Supertone/supertonic` — what this row used to point at — is v1: English
       # only, and the reason the row read `("en", "ko")`. The workbook asks for
       # 31 languages, which is exactly `supertonic-3`'s documented set, so the
       # row was pointing at the wrong release rather than overreaching. Listed
       # below are that set intersected with the corpus's 40 (`bg et hr lt lv sk
       # sl` are documented but outside the corpus), best-ranked first. v2 (5
       # languages) and v1 stay as candidates so the row still resolves if the
       # -3 repo ever goes; the recipe reads which one it got and adjusts.
       languages=("en", "hi", "ar", "fr", "pt", "ru", "id", "de", "ja", "tr",
                  "vi", "ko", "it", "pl", "uk", "nl", "ro", "el", "cs", "hu",
                  "sv", "fi", "da", "es"),
       note="pure ONNX Runtime, 66M params, CPU-only providers upstream — the "
            "one row in this catalog that scales on the 56 cores instead of "
            "competing for a GPU"),
    _m("MOSS-TTS / VoiceGenerator family",
       candidates=("fnlp/MOSS-TTSD-v0.5",), search_terms=("MOSS-TTSD",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"), shares_weights_with="MOSS-TTS Delay"),
    _m("SoulX",
       candidates=("Soul-AILab/SoulX-Podcast-1.7B", "Soul-AILab/SoulX-Podcast-1.7B-base"),
       search_terms=("SoulX TTS", "SoulX-Podcast"),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="cli/tts.py requires --prompt_text; the LLM is conditioned on the "
            "prompt's text tokens beside its speech tokens and mis-aligns "
            "without them"),
    _m("Echo-TTS",
       candidates=("jordand/echo-tts-base", "jordand/echo-tts-no-speaker"),
       search_terms=("Echo-TTS", "EchoTTS speech synthesis"),
       engine="echo", voice="clone", languages=("en",),
       note="not a transformers model — `jordand/echo-tts-base` has no "
            "`config.json`, only 5.6 GB of weights and a 330 KB PCA state, and "
            "the geometry lives in the reference repo's "
            "`load_model_from_hf`. Needs a second, separate 1.87 GB download: "
            "the Fish Speech S1-DAC autoencoder, which is what turns latents "
            "into audio and references into speaker conditions. That the row "
            "is doable at all is down to `jordand/fish-s1-dac-min` being an "
            "ungated mirror of it — the upstream Fish weights are behind the "
            "same gate as Fish-OpenAudio-S1-mini. NON-COMMERCIAL: the weights "
            "are CC-BY-NC-SA-4.0 and the generated audio inherits the same "
            "licence from the S1-DAC, which upstream states explicitly, so this "
            "is a licence on the corpus and not just on the code. The second "
            "candidate is the speaker-tower ablation and is not used — it would "
            "give one anonymous voice where the sheet asks for cloning. "
            "Generation is a fixed-size latent block (640 latents = 29.7 s max) "
            "that the model fits the text into, so the recipe sizes the block "
            "from the text and treats upstream's `find_flattening_point` as a "
            "completeness check: no trailing silence means the prompt was "
            "truncated, and with no ASR pass in this project that is the only "
            "signal there is"),
    _m("OmniVoice",
       candidates=("k2-fsa/OmniVoice",),
       search_terms=("OmniVoice TTS", "OmniVoice multilingual tts"),
       engine="omnivoice", voice="clone", needs_ref_text=True, languages=(),
       note="card enumerates ~700 languages; the resolver intersects with our 40. "
            "Hand-written recipe: `model_type: omnivoice` is not a transformers "
            "architecture, so nothing resolved until the `omnivoice` package was "
            "installed and imported by name. `needs_ref_text` because "
            "`create_voice_clone_prompt` otherwise loads Whisper large-v3-turbo "
            "per worker to invent a transcript this pipeline already has. Weights "
            "are CC-BY-NC even though the code is Apache-2.0"),
    _m("Voxtral-TTS",
       candidates=("mistralai/Voxtral-4B-TTS-2603",),
       search_terms=("Voxtral TTS", "Voxtral speech generation"),
       engine="vllm-omni", voice="preset",
       languages=("en", "fr", "es", "pt", "it", "nl", "de", "ar", "hi"),
       note="the earlier candidate `Voxtral-Mini-3B-2507` was the "
            "audio-*understanding* model and is not TTS; `Voxtral-4B-TTS-2603` "
            "is. Served through vllm-omni, so this is the second row in the "
            "run (with Maya1) that takes the sheet's vLLM fast path. Preset, "
            "not clone: the request API accepts `ref_audio`, but the open "
            "weights ship the codec decoder without the speaker encoder, so "
            "cloning dies at `encode_waveforms`. The 20 shipped voices cover "
            "all nine languages, so this row needs no MLAAD reference and "
            "cannot lose a language to a missing one. Weights and voices are "
            "CC BY-NC 4.0 — the only non-commercial licence in the run"),
    _m("Dots-TTS",
       candidates=("dots-studio/dots.tts-base", "dots-studio/dots.tts-mf"),
       search_terms=("dots.tts",),
       engine="dotstts", voice="clone", languages=("zh", "en")),
    _m("Kimi Audio 7B Instruct",
       candidates=("moonshotai/Kimi-Audio-7B-Instruct",),
       search_terms=("Kimi-Audio-7B-Instruct",),
       engine="transformers", voice="clone", languages=("zh", "en"),
       unsupported="audio understanding and spoken dialogue, not TTS. The "
                   "README's task tables are ASR, audio QA, emotion and scene "
                   "classification and VoiceBench; the word TTS appears "
                   "nowhere, and `infer.py` documents only ASR, audio-to-text "
                   "and audio-to-audio chat. `KimiAPromptManager` has no "
                   "read-this-verbatim mode: text in a user turn is a prompt "
                   "to answer, so a scraped transcript comes back replied to "
                   "or paraphrased, and only a per-clip ASR pass could tell "
                   "which — this pipeline has none. Nor is there cloning: the "
                   "prompt has no speaker slot and the detokenizer has one "
                   "fixed assistant voice, so `voice=\"clone\"` cannot be "
                   "honoured and the row's hours would all be one speaker. "
                   "Separately it does not fit: 42.6 GB of weights plus "
                   "THUDM/glm-4-voice-tokenizer and a whisper-large-v3 "
                   "encoder, both loaded unconditionally, against 51 GB free, "
                   "under a requirements file pinned to torch 2.6 with "
                   "flash-attn 2.7.4 and deepspeed 0.16.9 — no sm_120 kernels "
                   "in any of them"),
    _m("LongCat-AudioDiT",
       candidates=("meituan-longcat/LongCat-AudioDiT-3.5B", "meituan-longcat/LongCat-AudioDiT-1B"),
       search_terms=("LongCat AudioDiT",),
       engine="longcat", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="hand-written recipe: `model_type: audiodit` lives in a GitHub "
            "checkout that is not on PyPI, so it needs `SOURCE_CLONES`. "
            "`needs_ref_text` because the prompt transcript is prepended to the "
            "target text and the model reads the two as one utterance. No "
            "`synthesize_batch`: `forward` takes one scalar duration for the "
            "whole call, and the duration is estimated per clip from its text"),
    _m("LongCat-Next Audio",
       candidates=("meituan-longcat/LongCat-Next",),
       search_terms=("LongCat-Next",),
       engine="longcat", voice="clone", languages=("zh", "en"),
       note="any-to-any omni model; speech output path differs from AudioDiT. "
            "The TTS path itself is clean — a reference clip in the system turn "
            "('Replicate the voice in the audio clip'), the script in the user "
            "turn suffixed with <longcat_audiogen_start>, then "
            "`decode_audio_ids_and_save` through the bundled cosy24k vocoder at "
            "24 kHz. It is the size that rules it out",
       unsupported="does not fit this host. The snapshot is 161 GB (151 GB "
                   "without the lazily-loaded 10 GB image decoder) on a 250 GB "
                   "disk that had 87 GB free and about 146 GB free even if every "
                   "isolated venv were deleted — so it cannot be downloaded, let "
                   "alone coexist with the other 83 models and the audio staged "
                   "for upload. Weights are 156 GB of bf16 against 190 GiB across "
                   "two cards, where the card asks for at least 3x80 GB, leaving "
                   "nothing for KV cache or a second instance. A 78B-parameter "
                   "MoE (256 routed experts, 14 layers) with no FP8 or INT8 "
                   "release: the org's FP8 checkpoints are of Flash-Omni and "
                   "Flash-Chat, which are different and larger models"),
    _m("T5Gemma-TTS",
       candidates=("Aratako/T5Gemma-TTS-2b-2b",),
       search_terms=("T5Gemma-TTS",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("en", "zh", "ja"),
       note="zero-shot cloner, not preset: `inference_tts` takes a prompt of "
            "XCodec2 frames plus the reference's own transcript, and the "
            "reference's measured speaking rate is what sets the target "
            "duration the model paces itself against. Nothing auto-wires — the "
            "repo carries a `t5gemma_voice` backbone and no vocoder, the text "
            "tokenizer sits behind the (unaccepted) Gemma gate on "
            "google/t5gemma-2b-2b-ul2, and the 44.1 kHz XCodec2 fork it decodes "
            "with is only published as an sdist inside "
            "NandemoGHS/Anime-XCodec2-44.1kHz-v2. Gemma ToU + CC-BY-NC-4.0 "
            "weights over a CC-BY-NC codec"),
    _m("LEMAS-TTS",
       candidates=("LEMAS-Project/LEMAS-TTS",), search_terms=("LEMAS-TTS",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("it", "pt", "es", "fr", "de", "vi", "id", "ru", "en", "zh"),
       note="the Hub repo is weights only — the code is the GitHub checkout, "
            "driven through `lemas_tts.api.TTS`. `needs_ref_text` because an "
            "empty ref_text makes `preprocess_ref_audio_text` build a "
            "whisper-large-v3-turbo pipeline per worker to recover a "
            "transcript that is already in the clip's .txt sidecar"),
    _m("TinyTTS",
       candidates=("backtracking/tiny-tts",), search_terms=("TinyTTS", "tiny-tts"),
       engine="onnx", voice="preset", languages=("en",),
       note="four files, no README and no inference code, and the shipped "
            "`config.json` is a Bert-VITS2 leftover that disagrees with the "
            "tensors: it claims `num_tones: 6` / `num_languages: 1` where "
            "`G.pth` carries a (219, 32) symbol embedding, a (16, 32) tone "
            "embedding and a (10, 32) language embedding. 219 symbols and 16 "
            "tones is an exact match for MeloTTS, so the recipe drives "
            "`tinytts.onnx` with MeloTTS's English front end (EN language id 2, "
            "tone offset 7) and zeros for both BERT inputs, which is what "
            "`disable_bert: true` means. Single male speaker, 44.1 kHz, no "
            "cloning and no presets. CPU-only and torch-free — onnxruntime "
            "reaches RTF x73 on two threads and stops scaling past that, so "
            "like Matcha it wants worker count rather than a GPU slot; the "
            "whole env is 381 MB"),
    _m("SoproTTS",
       candidates=("samuel-vitorino/sopro",), search_terms=("Sopro TTS",),
       engine="sopro", voice="clone", languages=("en",),
       note="the sheet says preset and there are none: `encode_reference` "
            "refuses to run without a reference clip. 135M parameters of "
            "dilated convs over Mimi codes through the `sopro` PyPI package — "
            "the cheapest environment in the catalog"),
    _m("KugelAudio",
       candidates=("kugelaudio/kugelaudio-0-open",), search_terms=("KugelAudio",),
       engine="transformers", voice="clone",
       languages=("en", "de", "fr", "es", "it", "pt", "nl", "pl", "ru", "uk",
                  "cs", "ro", "hu", "sv", "da", "fi", "no", "el", "bg", "sk",
                  "hr", "sr", "tr"),
       note="bg, sk and hr added: the model card's table lists 23 languages "
            "and the sheet's 20 dropped those three. `voice=\"clone\"` is kept "
            "even though the open release removed cloning, because the recipe "
            "puts it back — upstream's `voices/*.pt` registry points at three "
            "files that were never uploaded (all 404), but the acoustic "
            "encoder that made them is still in the checkpoint, so the "
            "reference clip is encoded at load and passed as the `voice_cache` "
            "the supported path already accepts. Verified: a 263 Hz reference "
            "gives 249 Hz output where a 107 Hz one gives 116 Hz. Without that "
            "the row would be voiceless, not single-voiced"),
    _m("KokoClone",
       candidates=("PatnaikAshish/kokoclone",), search_terms=("KokoClone",),
       engine="onnx", voice="clone",
       languages=("en", "hi", "pt", "es", "ja", "zh", "it")),
    _m("Maya1",
       candidates=("maya-research/maya1",), search_terms=("Maya1 tts",),
       engine="vllm", voice="prompt", languages=("en",),
       note="the only `prompt`-voiced row: the speaker is a written "
            "description, not a clip or an embedding, so the recipe carries a "
            "fixed cast of ten. Genuinely served through vLLM with prefix "
            "caching over the shared description, and decoded by a separate "
            "24 kHz SNAC codec. The resolver's generic attempt failed on "
            "vLLM 0.26 rejecting `seed=None`; the recipe passes one"),
    _m("LuxTTS",
       candidates=("YatharthS/LuxTTS",), search_terms=("LuxTTS",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("en",),
       note="the sheet says preset and there are none — a 4-step ZipVoice "
            "distillation with a 48 kHz vocoder, zero-shot cloning only. "
            "`needs_ref_text` because `process_audio` otherwise runs "
            "whisper-base over the prompt in every worker to recover a "
            "transcript the .txt sidecar already has"),
    _m("MiMo-Audio",
       candidates=("XiaomiMiMo/MiMo-Audio-7B-Instruct", "XiaomiMiMo/MiMo-Audio-7B-Base"),
       search_terms=("MiMo-Audio xiaomi",),
       engine="transformers", voice="clone", languages=("zh", "en"),
       note="`tts_sft` accepts `prompt_speech`, but only two of "
            "`get_tts_sft_prompt`'s four branches actually put it in the "
            "prompt: with `instruct=None` the reference is encoded and then "
            "dropped. The recipe passes a neutral per-language style "
            "instruction purely to reach the cloning branch. That branch thinks "
            "before it speaks, which is where most of the time goes. The "
            "fallback candidate is the pretrained base model, which does not "
            "understand these SFT prompts; the recipe refuses it rather than "
            "producing noise"),
    _m("ZipVoice",
       candidates=("k2-fsa/ZipVoice",), search_terms=("ZipVoice k2-fsa",),
       engine="zipvoice", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="`generate_sentence` conditions on the prompt's *tokens*, so the "
            "reference transcript is a required argument with no fallback — "
            "there is no ASR anywhere in this repo to recover it"),
    _m("VieNeu-TTS",
       candidates=("pnnbao-ump/VieNeu-TTS-v3-Turbo", "pnnbao-ump/VieNeu-TTS-0.3B"),
       search_terms=("VieNeu-TTS",),
       engine="vieneu", voice="clone", languages=("vi", "en"),
       note="`engine` was neutts from the v1 finetune; v3 Turbo is a Qwen3 "
            "backbone over OpenMOSS's audio tokenizer, loaded through the "
            "`vieneu` SDK. Preset voices exist and are deliberately unused so "
            "the metadata's reference column stays truthful"),
    _m("Step-Audio-EditX",
       candidates=("stepfun-ai/Step-Audio-EditX",), search_terms=("Step-Audio-EditX",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       note="upstream exposes clone() and edit() and no preset speakers, and "
            "the clone prompt template has a slot for the reference clip's "
            "transcript; without one the output mumbles"),
    _m("SoulX-Podcast",
       candidates=("Soul-AILab/SoulX-Podcast-1.7B",), search_terms=("SoulX-Podcast",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("zh", "en"),
       shares_weights_with="SoulX"),
    _m("SoulX-Singer",
       candidates=("Soul-AILab/SoulX-Singer",), search_terms=("SoulX-Singer",),
       engine="transformers", voice="clone", languages=("zh", "en"),
       note="singing-voice model; produces sung rather than read speech",
       unsupported="score-conditioned singing synthesis: `cli.inference` takes "
                   "--prompt_metadata_path/--target_metadata_path/--phoneset_path "
                   "and a control of score|melody, and the metadata JSON carries "
                   "per-syllable durations, <SP>-segmented lyrics, phoneme "
                   "sequences and MIDI/F0 for both the prompt and the target. A "
                   "scraped prose transcript plus a speech reference cannot "
                   "supply a melody, and inventing one would put synthetic "
                   "singing into a read-speech corpus"),
    _m("Kimi-Audio",
       candidates=("moonshotai/Kimi-Audio-7B-Instruct", "moonshotai/Kimi-Audio-7B"),
       search_terms=("Kimi-Audio",),
       engine="transformers", voice="clone", languages=("zh", "en"),
       shares_weights_with="Kimi Audio 7B Instruct",
       unsupported="the same checkpoint as the `Kimi Audio 7B Instruct` row "
                   "and unsupported for the same reason — it is a spoken "
                   "dialogue model with no verbatim reading mode and no "
                   "speaker conditioning. Even if it were driven, these two "
                   "rows would emit the same fixed voice from the same "
                   "weights, so the sheet's 15.8 h here and 15.8 h there are "
                   "one model counted twice. The second candidate, "
                   "`Kimi-Audio-7B`, is the pretrained base, which is further "
                   "from a TTS than the instruct tune"),
    _m("Matcha-TTS",
       candidates=("litert-community/Matcha-TTS", "shivammehta25/Matcha-TTS"),
       search_terms=("Matcha-TTS",),
       engine="matcha", voice="single", languages=("en",),
       note="LiteRT export of the LJSpeech checkpoint, and the only live "
            "candidate: `shivammehta25/Matcha-TTS` is a 404 on the Hub. Four "
            "fp16 tflite graphs, 92 MB, CPU/XNNPACK only — no CUDA delegate "
            "exists, so this row wants worker count rather than a GPU slot. "
            "About 5.5x real time on four threads. The graphs are fixed-shape "
            "(256 symbols in, 512 mel frames = 5.94 s out), so the recipe "
            "splits longer scripts at sentence and clause boundaries; and "
            "because the export replaced espeak with a dictionary plus a "
            "DeepPhonemizer graph, the recipe expands numbers itself"),
    _m("KittenTTS",
       candidates=("KittenML/kitten-tts-nano-0.1", "KittenML/kitten-tts-nano-0.2",
                   "KittenML/kitten-tts-mini-0.1"),
       search_terms=("KittenTTS",),
       engine="onnx", voice="preset", languages=("en",)),
    _m("SILMA-TTS",
       candidates=("silma-ai/silma-tts",), search_terms=("SILMA tts",),
       engine="transformers", voice="clone", needs_ref_text=True,
       languages=("ar", "en"),
       note="an F5-TTS derivative distributed as the `silma-tts` PyPI package; "
            "the Hub repo is weights only. Zero-shot cloning only — the sheet "
            "said preset and there are none. `needs_ref_text` because "
            "`preprocess_ref_audio_text` falls back to whisper without one"),
    _m("piper-plus",
       candidates=("ayutaz/piper-plus", "rhasspy/piper-voices"),
       search_terms=("piper-plus tts",),
       engine="piper", voice="preset",
       languages=("en", "ja", "de", "es", "fr", "it", "zh", "ru"),
       shares_weights_with="Piper"),
    _m("Praxy Voice R6",
       candidates=("Praxel/praxy-voice-r6",), search_terms=("Praxy Voice R6",),
       engine="peft", voice="clone", languages=("hi", "ta", "te"),
       note="PEFT adapter: the base checkpoint must be resolved from adapter_config.json"),
    _m("Irodori-TTS 500M v2/v3",
       candidates=("Aratako/Irodori-TTS-500M-v3", "Aratako/Irodori-TTS-500M-v2",
                   "Aratako/Irodori-TTS-500M"),
       search_terms=("Irodori-TTS 500M",),
       engine="irodori", voice="clone", languages=("ja",),
       note="the earlier Irodori line — encoders trained from scratch rather "
            "than the fine-tuned ModernBERT-ja of v4. Same checkout, same "
            "recipe, different weights, so this row and `Irodori-TTS` do not "
            "duplicate each other"),
    _m("dots.tts / dots.tts-soar",
       candidates=("dots-studio/dots.tts-soar", "dots-studio/dots.tts-base"),
       search_terms=("dots.tts soar",),
       engine="dotstts", voice="clone", languages=("zh", "en")),
])


def source_for(name: str) -> ModelSource:
    """Look up a workbook row's source entry, tolerating unknown names."""
    if name in MODELS:
        return MODELS[name]
    return ModelSource(name=name, search_terms=(name,), engine="unknown")


def match_names(wanted: Iterable[str]) -> list[str]:
    """Catalog keys for the names or slugs a caller asked for.

    `MODELS` is keyed by the workbook's exact model name, which is not what
    anyone types: every other command's `--only` takes the slug, because that is
    what the reports, the S3 prefixes and the plan all print. Accepting only the
    name meant `--only NeuTTS-Air-Nano` fell through `source_for`'s tolerance for
    unknown rows and resolved a *stub* — no candidate repos, its own slug as the
    search term — which reported `not_found: no candidates and no search hits`
    for a row whose repo is fine, and then wrote the stub into the catalog under
    the slug as a brand new 85th model. Two rows got that treatment before it was
    noticed and three more resolved against a stub that happened to find the
    right repo by search, losing their engine, note and curated language list on
    the way.

    So: match on name or slug, case-insensitively, and raise on anything that
    matches neither. A typo here is a typo, not a missing model.
    """
    from axory.plan import slugify

    index: dict[str, str] = {}
    for key in MODELS:
        index.setdefault(key.lower(), key)
        index.setdefault(slugify(key).lower(), key)

    matched: list[str] = []
    unknown: list[str] = []
    for item in wanted:
        key = index.get(str(item).strip().lower())
        if key is None:
            unknown.append(str(item))
        elif key not in matched:
            matched.append(key)
    if unknown:
        raise KeyError(
            "no catalog row is named or slugged " + ", ".join(repr(u) for u in unknown)
        )
    return matched
