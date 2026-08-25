"""Seeds the registry with the sources verified in the architecture research pass
(see docs/pipeline-architecture.html) and a small handful of hand-written transcripts,
then plans the POC's generation jobs.

This is intentionally small: deliverable #17 asks for a POC with one self-hosted model
and one API-based model, not a production-scale plan. transcript_gen.py (the real
AI-assisted transcript service from the brief) is a separate, later milestone — these
few transcripts exist only to exercise the pipeline end to end.

Global variables:
    DB_PATH: Registry database to seed, taken from `registry.DB_PATH`.
    TRANSCRIPTS: The hand-written seed lines, each a dict of `text` plus its
        `language`, `domain`, and `scenario` labels. Enough to prove the
        pipeline works, not enough for a real run — use
        `bulk_seed_transcripts.py` or `transcript_gen.py` for volume.

This module defines no classes.
"""
import hashlib
import os

from dotenv import load_dotenv
load_dotenv()

import registry as reg
from voice_planning import resolve_voices, assign_voices_to_transcripts, GENDER_NEUTRAL_MODELS

DB_PATH = reg.DB_PATH


def seed_sources() -> None:
    # --- synthetic / API-based -------------------------------------------------
    reg.upsert_source(
        source_id="elevenlabs-v2", source_type="tts_model", data_class="synthetic",
        name="ElevenLabs Multilingual v2", adapter_key="elevenlabs", provider="ElevenLabs",
        hosting="api", license_name="commercial API ToS", commercial_use_ok=True,
        languages=["en", "hi"], voice_cloning=True, output_format="pcm_44100",
        status="approved", max_retries=5, db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="deepgram-aura2", source_type="tts_model", data_class="synthetic",
        name="Deepgram Aura-2", adapter_key="deepgram", provider="Deepgram", hosting="api",
        license_name="commercial API ToS", commercial_use_ok=True, languages=["en"],
        output_format="linear16", status="approved", max_retries=2, db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="kokoro-82m", source_type="tts_model", data_class="synthetic",
        name="Kokoro-82M (local OSS API)", adapter_key="kokoro", provider="hexgrad",
        source_url="https://huggingface.co/hexgrad/Kokoro-82M",
        license_name="Apache-2.0", commercial_use_ok=True, languages=["en"],
        hosting="api", output_format="wav_24000",
        status="approved", max_retries=2, db_path=DB_PATH,
    )
    # Registered ahead of having a real key: status stays "discovered" (not
    # "approved") so _pick_sources_for_language/activate_only never select it
    # for real jobs until an operator sets OPENAI_TTS_API_KEY (+
    # OPENAI_TTS_API_URL=https://api.openai.com/v1/audio/speech,
    # OPENAI_TTS_MODEL=tts-1 or gpt-4o-mini-tts) and runs
    # `python -m pipeline approve openai-tts-1`. The c_models.OpenAICompatibleTTS
    # adapter itself needs no code changes — it's already fully env-var-driven.
    reg.upsert_source(
        source_id="openai-tts-1", source_type="tts_model", data_class="synthetic",
        name="OpenAI TTS", adapter_key="openai_tts", provider="OpenAI",
        source_url="https://platform.openai.com/docs/guides/text-to-speech",
        license_name="commercial API ToS", commercial_use_ok=True, languages=["en"],
        hosting="api", output_format="wav",
        status="discovered", max_retries=2, db_path=DB_PATH,
    )

    # --- synthetic / self-hosted, verified MIT license --------------------------
    reg.upsert_source(
        source_id="bark-oss", source_type="tts_model", data_class="synthetic",
        name="Suno Bark", adapter_key="bark", provider="Suno",
        source_url="https://github.com/suno-ai/bark", license_name="MIT",
        commercial_use_ok=True, languages=["en"], hosting="self_hosted",
        status="approved", max_retries=1, db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="vallex-oss", source_type="tts_model", data_class="synthetic",
        name="VALL-E-X (Plachtaa)", adapter_key="vallex", provider="Plachtaa",
        source_url="https://github.com/Plachtaa/VALL-E-X", license_name="MIT",
        commercial_use_ok=True, languages=["en", "zh", "ja"], hosting="self_hosted",
        status="approved", max_retries=1, db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="chatterbox-oss", source_type="tts_model", data_class="synthetic",
        name="Resemble AI Chatterbox", adapter_key="chatterbox", provider="Resemble AI",
        source_url="https://github.com/resemble-ai/chatterbox", license_name="MIT",
        commercial_use_ok=True, languages=["en"], voice_cloning=True, hosting="self_hosted",
        status="approved", max_retries=1, db_path=DB_PATH,
    )

    # --- self-hosted, license unresolved -> gated out of the claimable pool -----
    reg.upsert_source(
        source_id="capacitron-blizzard2013", source_type="tts_model", data_class="synthetic",
        name="Coqui Capacitron (Blizzard2013)", adapter_key="capacitron", provider="Coqui",
        license_name="unresolved — check TTS/.models.json per-model license before use",
        commercial_use_ok=False, languages=["en"], hosting="self_hosted",
        status="discovered", db_path=DB_PATH,
    )

    # --- real / bonafide, verified commercial-clean -----------------------------
    reg.upsert_source(
        source_id="common-voice-hi", source_type="real_corpus", data_class="bonafide",
        name="Mozilla Common Voice 17.0 (Hindi)", adapter_key="mozilla-foundation/common_voice_17_0",
        provider="Mozilla", hosting="api", license_name="CC0-1.0", commercial_use_ok=True,
        languages=["hi"], status="approved", db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="fleurs-hi", source_type="real_corpus", data_class="bonafide",
        name="Google FLEURS (Hindi, hi_in)", adapter_key="google/fleurs", provider="Google",
        hosting="api", license_name="CC-BY-4.0", commercial_use_ok=True,
        languages=["hi"], status="approved", db_path=DB_PATH,
    )
    # Tiny Hub fixture used to prove bonafide streaming E2E when gated corpora
    # (Common Voice terms / empty HF_TOKEN) are unavailable in the local env.
    reg.upsert_source(
        source_id="librispeech-dummy", source_type="real_corpus", data_class="bonafide",
        name="LibriSpeech ASR dummy (HF internal testing)", adapter_key="hf-internal-testing/librispeech_asr_dummy",
        provider="Hugging Face", hosting="api", license_name="CC-BY-4.0", commercial_use_ok=True,
        languages=["en"], status="approved", db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="librispeech-clean", source_type="real_corpus", data_class="bonafide",
        name="LibriSpeech clean (openslr)", adapter_key="openslr/librispeech_asr",
        provider="OpenSLR", hosting="api", license_name="CC-BY-4.0", commercial_use_ok=True,
        languages=["en"], status="approved", db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="mls-en", source_type="real_corpus", data_class="bonafide",
        name="Multilingual LibriSpeech (English)", adapter_key="facebook/multilingual_librispeech",
        provider="Meta", hosting="api", license_name="CC-BY-4.0", commercial_use_ok=True,
        languages=["en"], status="approved", db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="common-voice-en", source_type="real_corpus", data_class="bonafide",
        name="Mozilla Common Voice 17.0 (English)", adapter_key="mozilla-foundation/common_voice_17_0",
        provider="Mozilla", hosting="api", license_name="CC0-1.0", commercial_use_ok=True,
        languages=["en"], status="approved", db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="voxceleb1", source_type="real_corpus", data_class="bonafide",
        name="VoxCeleb1 (HF stream)", adapter_key="ProgramComputer/voxceleb",
        provider="VoxCeleb", hosting="api", license_name="research-only",
        commercial_use_ok=False, languages=["en"], status="approved", db_path=DB_PATH,
    )
    reg.upsert_source(
        source_id="ingest-manifest", source_type="real_corpus", data_class="bonafide",
        name="Consented ingest manifest (podcasts/YouTube/telephone/enterprise)",
        adapter_key="ingest_manifest", provider="Internal", hosting="self_hosted",
        license_name="per-row consent", commercial_use_ok=False, languages=["en"],
        status="approved", db_path=DB_PATH,
        install_notes=(
            "Provide a CSV manifest via INGEST_MANIFEST_CSV with columns: "
            "uri, license, consent_id, language, source_channel, channel_type"
        ),
    )

    # --- synthetic, self-hosted, non-commercial license -> research/eval only ---
    reg.upsert_source(
        source_id="mms-tts-hin", source_type="tts_model", data_class="synthetic",
        name="facebook/mms-tts-hin", adapter_key="hf_tts", provider="Meta",
        source_url="https://huggingface.co/facebook/mms-tts-hin", license_name="CC-BY-NC-4.0",
        commercial_use_ok=False, languages=["hi"], hosting="self_hosted",
        status="approved", db_path=DB_PATH,
    )


TRANSCRIPTS = [
    dict(text="Please confirm the one-time password sent to your registered mobile number "
              "ending in 4821.",
         language="English", domain="banking", scenario="otp_verification"),
    dict(text="Your account balance as of today is twelve thousand four hundred and fifty "
              "rupees.",
         language="English", domain="banking", scenario="balance_inquiry"),
    dict(text="I'm sorry to hear that, let me look into your refund request right away.",
         language="English", domain="customer_support", scenario="complaint_handling",
         emotion="empathetic"),
    dict(text="Thank you for calling, is there anything else I can help you with today?",
         language="English", domain="customer_support", scenario="call_closing"),
    dict(text="A transaction of two thousand three hundred rupees was made at store number "
              "seventeen on the fourteenth of March.",
         language="English", domain="banking", scenario="transaction_alert"),
    dict(text="Could you please spell your full name and date of birth for verification?",
         language="English", domain="customer_support", scenario="identity_verification"),
]


def seed_transcripts() -> list[str]:
    """Deterministic IDs (hash of the text) so re-running this script — which will
    happen, e.g. after adding a source's credentials — is a no-op here instead of
    silently minting a second batch of transcripts and jobs (see registry.add_transcript,
    which is INSERT OR IGNORE precisely so this is safe)."""
    ids = []
    for t in TRANSCRIPTS:
        transcript_id = f"txn_seed_{hashlib.md5(t['text'].encode()).hexdigest()[:16]}"
        ids.append(reg.add_transcript(transcript_id=transcript_id, gen_model="hand_written_seed",
                                       prompt_version="v0", db_path=DB_PATH, **t))
    return ids


def plan_jobs(transcript_ids: list[str], samples_per_source: int = 2) -> str:
    run_id = reg.start_pipeline_run(triggered_by="seed_registry.py")

    tts_sources = reg.list_sources(status="approved", data_class="synthetic")
    for source in tts_sources:
        female = samples_per_source // 2
        male = samples_per_source - female
        if source["adapter_key"] in GENDER_NEUTRAL_MODELS:
            female, male = samples_per_source, 0
        try:
            api_key = os.getenv("ELEVENLABS_API_KEY") if source["adapter_key"] == "elevenlabs" else None
            _, voice_plan = resolve_voices(source["adapter_key"], female, male, api_key=api_key)
        except Exception as exc:
            print(f"  [skip] {source['source_id']}: no voice plan ({exc})")
            continue

        pairs = assign_voices_to_transcripts(transcript_ids[:samples_per_source], voice_plan)
        for transcript_id, voice_name in pairs:
            job_id = reg.create_job(
                source_id=source["source_id"], transcript_id=transcript_id,
                voice_id=voice_name, generation_config={"language_label": "en"},
                pipeline_run_id=run_id, db_path=DB_PATH,
            )
            print(f"  job {job_id}  source={source['source_id']}  voice={voice_name}")

    real_sources = reg.list_sources(status="approved", data_class="bonafide")
    for source in real_sources:
        sid = source["source_id"]
        adapter = source["adapter_key"]
        if sid == "common-voice-hi":
            hf_config, text_column, lang, language, split = "hi", "sentence", "hi", "Hindi", "train"
        elif sid == "common-voice-en":
            hf_config, text_column, lang, language, split = "en", "sentence", "en", "English", "train"
        elif sid == "fleurs-hi":
            hf_config, text_column, lang, language, split = "hi_in", "transcription", "hi", "Hindi", "train"
        elif sid in ("librispeech-dummy", "librispeech-clean"):
            hf_config, text_column, lang, language, split = "clean", "text", "en", "English", "validation"
        elif sid == "mls-en":
            hf_config, text_column, lang, language, split = "english", "text", "en", "English", "train"
        elif sid == "voxceleb1":
            hf_config, text_column, lang, language, split = None, "text", "en", "English", "train"
        elif adapter == "ingest_manifest":
            hf_config, text_column, lang, language, split = None, "text", "en", "English", "train"
        else:
            hf_config, text_column, lang, language, split = None, "sentence", "unknown", "Unknown", "train"

        for i in range(samples_per_source):
            placeholder_id = reg.add_transcript(
                transcript_id=f"txn_seed_realcorpus_{source['source_id']}_{i}",
                text="(streamed — pending)", language=language, language_code=lang,
                domain="real_corpus_stream", gen_model="n/a", db_path=DB_PATH,
            )
            job_id = reg.create_job(
                source_id=source["source_id"], transcript_id=placeholder_id, voice_id=None,
                generation_config={
                    "hf_config": hf_config, "hf_split": split, "text_column": text_column,
                    "language_label": lang, "stream_index": i,
                },
                pipeline_run_id=run_id, db_path=DB_PATH,
            )
            print(f"  job {job_id}  source={source['source_id']}  (real corpus pull #{i})")

    return run_id


if __name__ == "__main__":
    reg.init_db(DB_PATH)
    seed_sources()
    print(f"seeded {len(reg.list_sources(db_path=DB_PATH))} sources")
    txn_ids = seed_transcripts()
    print(f"seeded {len(txn_ids)} transcripts")
    run_id = plan_jobs(txn_ids, samples_per_source=2)
    print(f"pipeline_run_id={run_id}")
    print("job status counts:", reg.job_status_counts(pipeline_run_id=run_id, db_path=DB_PATH))
