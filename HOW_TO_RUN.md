# How to run

Commands to set up and run the synthetic audio dataset pipeline.

## 1. Setup (once)

```powershell
cd D:\C\Desktop\Framework_for_datageneration
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Fill `.env` with your keys (`AWS_*`, `S3_BUCKET_URI`, `ELEVENLABS_API_KEY`, `DEEPGRAM_API_KEY`, optional `HF_TOKEN`, `ANTHROPIC_API_KEY`).

Activate the venv every new terminal:

```powershell
.\.venv\Scripts\activate
```

---

## 2. Main commands

List sources:

```powershell
python -m pipeline sources
python -m pipeline discover --limit 40
python -m pipeline run elevenlabs
python -m pipeline status
```

Check status (jobs + sources):

```powershell
python -m pipeline status
```

---

## 3. Generate data (full batch)

Default is **1000 samples per source**. The worker drains the full queue, then builds manifests.

### ElevenLabs

```powershell
python -m pipeline run elevenlabs
```

### Deepgram

```powershell
python -m pipeline run deepgram
```

### Both APIs (ElevenLabs + Deepgram)

```powershell
python -m pipeline run api
```

### Hugging Face (bonafide / LibriSpeech dummy)

```powershell
python -m pipeline run huggingface
```

`master_meta_data.csv` is written automatically under the HF raw language folder (and updated on every sample). Same for Common Voice / FLEURS.

### Hugging Face Common Voice (Hindi)

Needs `HF_TOKEN` and Common Voice terms accepted on Hugging Face.

```powershell
python -m pipeline run common-voice
```

### Hugging Face FLEURS (Hindi)

Needs `HF_TOKEN`.

```powershell
python -m pipeline run fleurs
```

### Discover + run by Hugging Face name

```powershell
python -m pipeline discover --limit 40

# Models marked RUNNABLE (bark / chatterbox / kokoro) can be run by HF name:
python -m pipeline run ResembleAI/chatterbox --samples 10
python -m pipeline run suno/bark-small --samples 10
python -m pipeline run hexgrad/Kokoro-82M --samples 10   # needs kokoro server

# Any Hub TTS model auto-wires — no per-model code changes:
#   cached recipe → transformers pipeline → generic Auto* → LLM+README recipe (probed)
python -m pipeline run bosonai/higgs-tts-2-3b-base --samples 10
python -m pipeline run SWivid/F5-TTS --samples 10
# First run for a new model may install packages + probe; recipe caches under .cache/tts_recipes/
# AUTO_INSTALL_TTS_DEPS=1 and AUTO_TTS_LLM_SOLVE=1 are on by default.
```

### Kokoro (local OSS API)

Terminal 1 — start the server:

```powershell
pip install -r requirements-kokoro.txt
python -m tts_servers.kokoro_server
```

Terminal 2 — run the pipeline:

```powershell
python -m pipeline run kokoro
```

Optional in `.env`:

```env
KOKORO_API_URL=http://127.0.0.1:8000/v1/tts
KOKORO_API_KEY=
```

---

## 4. Optional flags

Smoke test (small batch):

```powershell
python -m pipeline run elevenlabs --samples 10
```

Plan jobs only (no worker):

```powershell
python -m pipeline run deepgram --plan-only
```

Skip manifest at the end:

```powershell
python -m pipeline run api --skip-manifest
```

---

## 5. Queue / manifests only

Drain existing jobs:

```powershell
python -m pipeline worker --worker-id w1
```

Rebuild manifests:

```powershell
python -m pipeline manifest
```

Small multi-source POC seed (not the full 1000 batch):

```powershell
python -m pipeline seed
python -m pipeline worker --worker-id w1
python -m pipeline manifest
```

---

## 6. Haiku / Gemma transcripts (OSS TTS scripts)

Needs `ANTHROPIC_API_KEY` (default) **or** a local OpenAI-compatible LLM (Gemma).

```powershell
# Default: Claude Haiku
python transcript_gen.py --curriculum curriculum/oss_poc.json --source-id bark-oss

# Gemma via Ollama (example)
# $env:SCRIPT_LLM="openai_compat"
# $env:SCRIPT_LLM_BASE_URL="http://127.0.0.1:11434/v1"
# $env:SCRIPT_MODEL="gemma3:4b"
# python transcript_gen.py --curriculum curriculum/oss_poc.json --source-id bark-oss --backend openai_compat

python plan_from_transcripts.py --source-ids bark-oss --n-per-source 20
python -m pipeline worker --worker-id w1
python -m pipeline manifest
python -m pipeline export-csv --out transcripts.csv
```

### Dataset A / B / C and transcript sharing

Three dataset variants tag every planned job and flow through to manifests:

| Variant | `--dataset-variant` | Transcript content |
|---------|---------------------|-------------------|
| **B** (normal) | `normal` (default) | Banking/support scripts |
| **A** (near-silent) | `near_silent` | Non-lexical hums/fillers only |
| **C** (hybrid) | `hybrid` | Mix of A + B (`--hybrid-ratio`, default 0.5) |

**Share modes** control whether multiple TTS sources see the same transcript IDs:

| Mode | Behavior |
|------|----------|
| `shared` | Same transcript list for every source (default) |
| `unique` | Disjoint transcript pools per source |
| `mixed` | First `--share-ratio` of each source's budget shared; remainder unique |

**Dataset A — generate near-silent transcripts (no LLM):**

```powershell
python bulk_seed_transcripts.py --n 200 --utterance-kind near_silent
# or with LLM curriculum:
python transcript_gen.py --curriculum curriculum/near_silent_nonlexical.json --source-id bark-oss
```

**Plan OSS jobs with sharing:**

```powershell
python plan_from_transcripts.py --source-ids bark-oss,kokoro-82m --n-per-source 20 `
  --dataset-variant near_silent --share-mode mixed --share-ratio 0.5
```

**Full pipeline run with hybrid variant:**

```powershell
python -m pipeline run api --samples 100 --dataset-variant hybrid --share-mode shared
```

Near-silent samples use relaxed silence validation so Dataset A is not auto-quarantined.

**Language balancing:**

```powershell
python -m pipeline run elevenlabs --samples 120 --languages en,hi
```

**Full experiment matrix** (all variant × share-mode cells):

```powershell
python -m pipeline matrix bark --samples 20 --languages en
```

**Manifests & evaluation** — see [docs/dataset-strategy.md](docs/dataset-strategy.md):

```powershell
python -m pipeline manifest --split-strategy both
python -m pipeline eval-report
```

Held-out TTS model lists live in `config/held_out_sources.json` (operator-edited).

**Real corpora shortcuts:** `librispeech`, `mls`, `common-voice-en`, `voxceleb`, `ingest` (consented CSV via `INGEST_MANIFEST_CSV`).

---

## 6b. Discover open-source TTS models

Scans Hugging Face Hub (optional GitHub). New rows land as `status=discovered` — **not** claimable until you approve.

```powershell
python -m pipeline discover --limit 40
# optional: python -m pipeline discover --limit 20 --github

python -m pipeline status

# After license review, approve (optionally set HTTP adapter):
python -m pipeline approve <source_id> --adapter-key openai_tts --commercial-ok
```

HTTP TTS servers (Kokoro-style or OpenAI `/v1/audio/speech`) use adapter `openai_tts` with `OPENAI_TTS_API_URL` in `.env`.

---

## 7. Master metadata CSV

You do **not** need to write rows by hand. The worker updates `master_meta_data.csv` as samples land, and `pipeline run` rebuilds it at the end.

Rebuild anytime:

```powershell
python -m pipeline master-meta --source huggingface
python -m pipeline master-meta --source deepgram
python -m pipeline master-meta --provider "Hugging Face"
python -m pipeline master-meta
```

---

## 8. Shortcuts

Same as `python -m pipeline …`:

```powershell
.\pipeline.cmd run elevenlabs
.\pipeline.cmd status
```

Git Bash / WSL:

```bash
./pipeline.sh run elevenlabs
./pipeline.sh status
```

---

## Help

```powershell
python -m pipeline --help
python -m pipeline run --help
```
