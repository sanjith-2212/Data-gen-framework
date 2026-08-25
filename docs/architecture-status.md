# Architecture status — implemented POC

**Status:** implemented POC + Haiku transcript factory (2026-07-23)  
**Source draft:** `pipeline-architecture.pdf` (earlier header *“awaiting sign-off, no code yet”* is obsolete)

This note reconciles that draft with the repo as it exists today.

## Design decisions (§9) — ratified by implementation

| Question | Decision |
|----------|----------|
| Job ledger | SQLite now; DynamoDB + SQS at fleet scale |
| Bonafide audio | Hugging Face `datasets` streaming |
| Retries | Per-source `max_retries`; transient backoff 2→4→8s; permanent → quarantine; circuit breaker pauses hot sources |
| Voice planning | `voice_planning.py` |
| Transcript factory | Claude Haiku (`transcript_gen.py`) with curriculum JSON + optional TTS source profile |

## File map (§6) — updated

| File | Draft status | Actual |
|------|--------------|--------|
| `registry.py` | to build | **Built** |
| `worker.py` | to build | **Built** (+ stale-job reset + close idle runs) |
| `validator.py` | to build | **Built** (signal checks; ASR deferred) |
| `s3_writer.py` | implied | **Built** |
| `real_corpus_adapter.py` | to build | **Built** |
| `manifest.py` | to build | **Built** |
| `seed_registry.py` / `voice_planning.py` | — | **Built** |
| `transcript_gen.py` | to build | **Built** (Claude Haiku + `curriculum/`) |
| `plan_from_transcripts.py` | — | **Built** |
| `base.py` `provider_raw` + strict MetaData | keep, extend | **Partial** |

## Build order (§8) — completion

1. SQLite schema + CRUD — done  
2. Worker wrapping adapters — done  
3. Validator + standardizer — done  
4. Deterministic S3 puts — done  
5. HF real corpus as bonafide — done (POC via `librispeech-dummy`; CV/FLEURS need `HF_TOKEN`)  
6. First manifests end-to-end — done  
7. AI transcript factory — done (`transcript_gen.py` + Haiku)

## Deliverable #17 POC proof

End-to-end samples exist for:

- **API TTS:** ElevenLabs, Deepgram  
- **Self-hosted TTS:** Bark  
- **Bonafide:** HF streamed LibriSpeech dummy (`data_class=bonafide`)

## Still deferred (by design)

- Full AWS (SQS, DynamoDB, ECS, Batch, Secrets Manager, Glue/Athena)  
- ASR alignment / WER / language ID in validator  
- Augmentation tree under `augmented/`  
- Fully automatic local adapters for every new TTS architecture (HTTP `openai_tts` template covers server-shaped models; exotic torch repos stay semi-manual)

## Discovery + script LLM

```powershell
python -m pipeline discover --limit 40
python -m pipeline approve <source_id> --adapter-key openai_tts
# Scripts: Haiku (default) or Gemma via SCRIPT_LLM=openai_compat
python transcript_gen.py --curriculum curriculum/oss_poc.json --source-id bark-oss
python -m pipeline export-csv --out transcripts.csv
```

## Haiku / Gemma API key

- Anthropic: https://console.anthropic.com/settings/keys → `ANTHROPIC_API_KEY`
- Gemma (Ollama example): `SCRIPT_LLM=openai_compat`, `SCRIPT_LLM_BASE_URL=http://127.0.0.1:11434/v1`, `SCRIPT_MODEL=gemma3:4b`
