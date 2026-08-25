# Full architecture — Synthetic Audio Dataset Pipeline

Plain-English guide to **what this system is**, **how data moves**, and **what each piece does**.

---

## 1. What this system is for

We build a **training dataset for deepfake-audio detectors**.

Detectors need two kinds of audio:

| Class | Meaning | How we get it |
|-------|---------|----------------|
| **Bonafide** | Real human speech | Stream from Hugging Face corpora (LibriSpeech dummy, Common Voice, FLEURS) |
| **Synthetic / spoof** | Computer-generated speech | Text-to-speech (TTS) APIs and open-source TTS models |

Every sample is validated, stored on **Amazon S3**, indexed in a **SQLite registry**, and listed in **train / val / test manifests**.

This is **text-to-speech** (and real speech ingest) — **not** voice-to-text.

---

## 2. Big picture (whole pipeline)

```mermaid
flowchart TB
  subgraph INPUTS["Inputs"]
    CURR["Curriculum JSON\n(domains / scenarios)"]
    TEMPL["Template bulk scripts\n(bulk_seed_transcripts)"]
    HF["Hugging Face corpora\n(real audio + text)"]
  end

  subgraph SCRIPTS["Script factory optional"]
    HAIKU["Claude Haiku\nANTHROPIC_API_KEY"]
    TXN["Transcripts table\n(words to speak)"]
    CURR --> HAIKU
    HAIKU --> TXN
    TEMPL --> TXN
  end

  subgraph LEDGER["Job ledger SQLite"]
    SRC["Sources\n(elevenlabs, bark, HF, …)"]
    JOBS["Jobs\nsource × transcript × voice"]
    SAMP["Samples\npassed / failed"]
    SRC --> JOBS
    TXN --> JOBS
  end

  subgraph WORK["Workers"]
    W["worker.py\nclaim → generate → validate → upload"]
    AD_API["API TTS\nElevenLabs / Deepgram / Kokoro HTTP"]
    AD_OSS["Self-hosted TTS\nBark / VALL-E-X / …"]
    AD_HF["HF stream adapter\nbonafide audio"]
    W --> AD_API
    W --> AD_OSS
    W --> AD_HF
  end

  subgraph QC["Quality"]
    VAL["validator.py\nsignal checks + 16 kHz mono"]
  end

  subgraph STORE["Amazon S3"]
    RAW["raw/ … original.wav + metadata.json\n+ master_meta_data.csv"]
    STD["standardized/ … training wavs"]
    QUAR["quarantine/ … failed audio"]
    MAN["manifests/ train val test JSONL"]
  end

  HF --> AD_HF
  JOBS --> W
  AD_API --> VAL
  AD_OSS --> VAL
  AD_HF --> VAL
  VAL -->|pass| RAW
  VAL -->|pass| STD
  VAL -->|fail| QUAR
  RAW --> SAMP
  STD --> MAN
  MAN --> DET["Deepfake detector training"]
```

**One sentence:**  
Scripts (or real HF clips) become **jobs** → **workers** run TTS or stream real audio → **validate** → save to **S3** → build **manifests** for training.

---

## 3. Two paths (do not mix them up)

```mermaid
flowchart LR
  subgraph SYN["Synthetic path spoof"]
    A1["Scripts\nHaiku OR templates"] --> A2["TTS model\nEL / Deepgram / Bark / Kokoro"]
    A2 --> A3["Fake speech audio"]
  end

  subgraph REAL["Bonafide path real"]
    B1["HF dataset row"] --> B2["Already has audio + text"]
    B2 --> B3["Real speech audio"]
  end

  SYN --> PIPE["Same worker + validator + S3 + manifests"]
  REAL --> PIPE
```

| Command / flow | Scripts from LLM? | Speech from |
|----------------|-------------------|-------------|
| `pipeline run elevenlabs` / `deepgram` / `api` | No (template bulk text) | Paid TTS APIs |
| `transcript_gen` → `plan_from_transcripts` → `worker` | **Yes (Haiku)** | OSS TTS (Bark, Kokoro, …) |
| `pipeline run huggingface` / `common-voice` / `fleurs` | **No** | Real HF audio |

**Scripting** = writing the **words to speak** (a short sentence).  
**TTS** = turning those words into **voice audio**.  
**Haiku** only does scripting. It never speaks.

---

## 4. Per-sample life (one job)

```mermaid
sequenceDiagram
  participant Plan as Planner
  participant DB as SQLite registry
  participant W as Worker
  participant Gen as Adapter TTS or HF
  participant V as Validator
  participant S3 as Amazon S3

  Plan->>DB: Create job source + transcript + voice
  W->>DB: Claim next pending job
  W->>Gen: generate text or stream HF row
  Gen-->>W: WAV file + metadata
  W->>V: Check audio + convert to 16 kHz mono
  alt Pass
    W->>S3: raw original.wav + metadata.json
    W->>S3: Update master_meta_data.csv
    W->>S3: standardized wav
    W->>DB: sample passed, job succeeded
  else Fail
    W->>S3: quarantine
    W->>DB: job quarantined or retry
  end
```

---

## 5. Job states

```mermaid
stateDiagram-v2
  [*] --> pending
  pending --> claimed: worker claims
  claimed --> running: generation starts
  running --> succeeded: validation pass + S3
  running --> pending: transient error retry
  running --> quarantined: permanent fail or max retries
  pending --> cancelled: ops pause other sources
  succeeded --> [*]
  quarantined --> [*]
```

---

## 6. Components (what each file / piece does)

| Piece | Role in plain English |
|-------|------------------------|
| `pipeline/` CLI | One front door: `run`, `worker`, `manifest`, `status`, `master-meta` |
| `registry.py` | SQLite database: sources, transcripts, jobs, samples, runs |
| `seed_registry.py` | Registers known TTS / HF sources |
| `transcript_gen.py` | Claude Haiku writes scripts from a curriculum |
| `plan_from_transcripts.py` | Turns Haiku scripts into Bark/Kokoro (etc.) jobs |
| `bulk_seed_transcripts.py` | Template scripts for bulk EL/Deepgram jobs (`pipeline run api`) |
| `voice_planning.py` / `voice_ids.py` | Which voices to use and how many |
| `worker.py` | Claims a job, calls the right adapter, validates, uploads |
| `c_models.py` | API TTS adapters (ElevenLabs, Deepgram, Kokoro client) |
| `os_models.py` | Local OSS TTS (Bark, …) |
| `real_corpus_adapter.py` | Streams real HF audio |
| `validator.py` | QC + standardize to 16 kHz mono PCM |
| `s3_writer.py` | Deterministic S3 keys and uploads |
| `master_metadata.py` | Builds / updates `master_meta_data.csv` on S3 |
| `manifest.py` | train / validation / test JSONL lists |
| `tts_servers/kokoro_server.py` | Local Kokoro HTTP TTS server |
| `.env` | API keys, AWS, bucket URI, DB path |

---

## 7. Where files land on S3

```text
s3://<your-bucket>/
├── raw/dataset_version=v1/provider=<Provider>/model=<model-or-voice>/language=<lang>/
│     sample_id=<id>/
│       original.wav
│       metadata.json
│     master_meta_data.csv          ← auto-updated (all providers, including HF)
├── standardized/…                  ← 16 kHz training copies
├── manifests/dataset_version=v1/
│     train.jsonl
│     validation.jsonl
│     test.jsonl
│     dataset_summary.json
└── quarantine/…                    ← failed validation
```

Registry DB locally: `pipeline.db` (path from `PIPELINE_DB_PATH`).

---

## 8. How you run the main modes

### A) Commercial TTS (no Haiku)

```powershell
python -m pipeline run elevenlabs
python -m pipeline run deepgram
python -m pipeline run api
```

Plans ~1000 jobs, drains the queue, rebuilds master CSV + manifests.

### B) Haiku scripts → OSS TTS (Bark example)

```powershell
python transcript_gen.py --curriculum curriculum/oss_poc.json --source-id bark-oss
python plan_from_transcripts.py --prompt-version haiku_transcript_v1 --source-ids bark-oss --n-per-source 20
python -m pipeline worker --worker-id w1
python -m pipeline manifest
python -m pipeline master-meta --provider Suno
```

### C) Real speech from Hugging Face (no Haiku, no TTS)

```powershell
python -m pipeline run huggingface
```

### D) After any long worker run

```powershell
python -m pipeline manifest
python -m pipeline status
```

Copy-paste command sheet: [HOW_TO_RUN.md](../HOW_TO_RUN.md).

---

## 9. Keys and what they unlock

| Key | Used for |
|-----|----------|
| `ELEVENLABS_API_KEY` | ElevenLabs TTS |
| `DEEPGRAM_API_KEY` | Deepgram TTS |
| `ANTHROPIC_API_KEY` | Haiku **script writing only** |
| `HF_TOKEN` | Gated HF datasets / some downloads (CV, FLEURS, Kokoro weights) |
| `AWS_*` + `S3_BUCKET_URI` | Store audio and metadata |
| `KOKORO_API_URL` | Talk to local Kokoro server |

---

## 10. Today vs later (scale)

| Concern | Today (POC) | Later (fleet) |
|---------|-------------|----------------|
| Queue / ledger | SQLite | SQS + DynamoDB |
| Workers | Your laptop processes | ECS / Batch + GPU Spot |
| Scripts | Haiku + templates | Weekly automated curricula |
| New TTS discovery | Manual seed | Scraper → approve → generate |
| Analytics | SQLite + JSONL | Glue + Athena |

Adapters stay the same; only the broker and compute change.

---

## 11. Mental model (remember this)

1. **Goal** = labeled audio for deepfake detectors (real vs fake).  
2. **Script** = text line to speak.  
3. **Haiku** = optional script writer for OSS diversity.  
4. **TTS / HF** = where the audio comes from.  
5. **Worker** = factory worker that processes one job at a time.  
6. **S3** = warehouse.  
7. **Manifest** = shopping list for training (train/val/test).

If you only remember one diagram, use **section 2**. If you only remember one distinction, use **section 3**.
