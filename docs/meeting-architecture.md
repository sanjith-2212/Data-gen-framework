# Meeting brief — Synthetic Audio Dataset Pipeline

**Pitch:** We build a continuously refreshing dataset of **real (bonafide)** and **synthetic TTS** speech — with metadata, validation, and train/val/test manifests — so deepfake detectors can retrain as new TTS models appear.

**Proof today:** ~2,008 passed samples (~3.7 h audio) on `s3://dataset-demo-bucket-26` — mainly ElevenLabs + Deepgram (1,002 each), plus Bark & bonafide POC.

---

## 1. High-level architecture

```mermaid
flowchart LR
  sources[TTS_and_real_sources] --> registry[SQLite_registry]
  haiku[Claude_Haiku_scripts] --> transcripts[transcripts]
  registry --> jobs[generation_jobs]
  transcripts --> jobs
  jobs --> workers[parallel_workers]
  workers --> adapters[API_OSS_HF_adapters]
  adapters --> validate[validate_and_16kHz]
  validate -->|pass| s3raw[S3_raw_and_standardized]
  validate -->|fail| quarantine[S3_quarantine]
  s3raw --> manifests[train_val_test_JSONL]
  manifests --> train[Detector_training]
```

**Design rules (say these out loud):**

1. **Async jobs, not one long script** — unit of work is a claimed job row.  
2. **Bonafide vs synthetic is a source property** — never guessed per file.  
3. **Adapters share one interface** — `generate(transcript) → audio + metadata`.  
4. **POC on SQLite today** — same schema maps to DynamoDB + SQS later without rewriting adapters.

---

## 2. Per-sample data flow

```mermaid
sequenceDiagram
  participant Plan as Planner
  participant DB as Registry_SQLite
  participant W as Worker
  participant TTS as TTS_or_HF_adapter
  participant V as Validator
  participant S3 as Amazon_S3

  Plan->>DB: create jobs source x transcript x voice
  W->>DB: atomic claim next pending job
  W->>TTS: generate audio
  TTS-->>W: wav + MetaData
  W->>V: validate + standardize 16kHz
  alt passed
    W->>S3: raw original + metadata.json
    W->>S3: standardized wav + json
    W->>DB: sample passed + job succeeded
  else failed
    W->>S3: quarantine
    W->>DB: job quarantined
  end
```

---

## 3. Job lifecycle

```mermaid
stateDiagram-v2
  [*] --> pending
  pending --> claimed: worker_claim
  claimed --> running: generate_start
  running --> succeeded: validate_pass_S3
  running --> pending: transient_retry
  running --> quarantined: permanent_or_max_retries
  pending --> cancelled: ops_cancel
  succeeded --> [*]
  quarantined --> [*]
```

Retries: short backoff on timeouts/429/409; circuit breaker can pause a hot source.

---

## 4. Models / sources in play

| Source | Class | Hosting | Role in story |
|--------|-------|---------|----------------|
| ElevenLabs | synthetic | API | Premium / hard cases |
| Deepgram Aura-2 (28 voices) | synthetic | API | Bulk synthetic volume |
| Bark / Chatterbox / VALL-E-X | synthetic | Self-hosted OSS | Cheap scale + diversity |
| HF corpora (LibriSpeech dummy, CV, FLEURS) | bonafide | Streamed | Real speech labels |

**Script factory:** Claude Haiku (`transcript_gen.py`) writes domain scripts (banking/OTP/support) with TTS length/language constraints — critical for OSS models that cannot reuse the same 6 templates forever.

---

## 5. S3 shape (demo bucket)

```text
s3://dataset-demo-bucket-26/
├── raw/dataset_version=v1/provider=…/model=…/language=…/sample_id=…/
│     original.wav + metadata.json
│     (+ master_meta_data.csv under Deepgram language=en/)
├── standardized/…          # 16 kHz mono training wavs
├── manifests/…             # train / validation / test JSONL
├── quarantine/…
└── en/…                    # legacy flat layout (older volume proof)
```

Deepgram is split into `model=aura-2-*/` folders + aggregate `model=deepgram/` with **master_meta_data.csv**.

---

## 6. Today vs scale (one slide)

| Concern | Today | Later |
|---------|-------|-------|
| Queue | SQLite | SQS + DynamoDB |
| Compute | Local workers | ECS / Batch + GPU Spot |
| Scripts | Haiku + templates | Weekly automated curricula |
| Discovery | Manual seed | Scraper → approve → generate |
| Query | SQLite + JSONL | Glue + Athena |

---

## 7. Spoken outline (2 minutes)

1. **Why:** Detection is a data game; TTS releases are continuous.  
2. **What:** End-to-end data factory — scripts → generate → validate → S3 → manifests.  
3. **Proof:** ~2k samples live; Deepgram voice partitioning + master CSV; Haiku factory built.  
4. **Next:** OSS volume via Haiku curricula + HF real corpora; AWS only when we outgrow one machine.

Open the live canvas beside chat: **PipelineArchitectureMeeting** for a visual walkthrough.
