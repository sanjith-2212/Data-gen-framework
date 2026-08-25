# Synthetic Audio Dataset Pipeline

Broker-free, registry-driven pipeline for deepfake-audio detection data. Runs today on one machine (SQLite job ledger + local workers); designed to swap to SQS/DynamoDB/Batch later without rewriting adapters.

## Setup

```powershell
cd D:\C\Desktop\Framework_for_datageneration
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Configure `.env` with AWS, provider API keys, and optional `HF_TOKEN` / `ANTHROPIC_API_KEY`.

## How to run

Everything goes through one CLI:

```powershell
python -m pipeline --help
python -m pipeline sources
```

### Generate data for a source

```powershell
python -m pipeline run elevenlabs      # plans 1000 jobs, drains full queue, builds manifests
python -m pipeline run deepgram
python -m pipeline run huggingface
python -m pipeline run api             # ElevenLabs + Deepgram (1000 each)
python -m pipeline run kokoro          # local Kokoro server must be up
python -m pipeline run common-voice    # needs HF_TOKEN + CV terms
python -m pipeline run fleurs
```

Default is a **full batch of 1000 samples per source**. The worker keeps going until the queue is empty. For a smoke test only, pass a smaller count: `--samples 10`.

### Operations

```powershell
python -m pipeline status                 # job counts + source statuses
python -m pipeline worker --worker-id w1  # drain the existing queue
python -m pipeline manifest               # rebuild manifests only
python -m pipeline seed                   # small multi-source POC seed plan
```

Windows shortcut (same arguments):

```powershell
.\pipeline.cmd run elevenlabs
```

Git Bash / WSL:

```bash
./pipeline.sh run elevenlabs
```

## Claude Haiku transcript factory (OSS TTS)

For varied scripts on open-source models:

```powershell
python transcript_gen.py --curriculum curriculum/oss_poc.json --source-id bark-oss
python plan_from_transcripts.py --prompt-version haiku_transcript_v1 --source-ids bark-oss --n-per-source 20
python -m pipeline worker --worker-id w1
python -m pipeline manifest
```

Requires `ANTHROPIC_API_KEY` in `.env`. Larger curriculum: `curriculum/oss_scale.json`.

## Kokoro (local OSS API)

```powershell
pip install -r requirements-kokoro.txt
python -m tts_servers.kokoro_server          # leave running
# other terminal:
python -m pipeline run kokoro --samples 10
```

Details: [docs/kokoro-api-setup.md](docs/kokoro-api-setup.md)

## What the POC already proves

| Source | Class | Status |
|--------|-------|--------|
| ElevenLabs | synthetic (API) | passed samples |
| Deepgram Aura-2 | synthetic (API) | passed samples |
| Bark | synthetic (self-hosted) | passed samples |
| LibriSpeech dummy (HF stream) | bonafide | passed samples |

## Layout

| Module | Role |
|--------|------|
| `pipeline/` | CLI (`python -m pipeline …`) |
| `registry.py` | SQLite sources / transcripts / jobs / samples / runs |
| `seed_registry.py` | Source registration + POC seed plan |
| `worker.py` | Claim → generate → validate → S3 → ledger |
| `validator.py` | Signal QC + 16 kHz mono PCM16 standardize |
| `s3_writer.py` | Deterministic raw / standardized / quarantine keys |
| `manifest.py` | train/val/test JSONL + summary |
| `c_models.py` / `os_models.py` | TTS adapters |
| `real_corpus_adapter.py` | HF streaming bonafide adapter |
| `voice_planning.py` | Voice budget assignment |

## Docs

- [How to run](HOW_TO_RUN.md) — copy-paste commands
- [Full architecture](docs/architecture-full.md) — diagrams + plain-English walkthrough
- [Architecture status](docs/architecture-status.md)
- [100K-hour scale plan](docs/scale-100k.md)
- [Kokoro API setup](docs/kokoro-api-setup.md)
