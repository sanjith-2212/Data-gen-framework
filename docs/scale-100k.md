# Path to 100K hours

The architecture brief’s first goal is **POC + design**, not millions of files on day one. This appendix is how the current SQLite POC grows to **100,000 hours** of training audio without rewriting adapters.

## The math

| Assumption | Value |
|------------|-------|
| Target | 100,000 hours ≈ **360,000,000 seconds** |
| Avg clip length | 5–10 s |
| Approx utterances | **~36M–72M jobs** |
| Standardized 16 kHz mono PCM16 | ~**11.5 TB** audio alone |
| With raw originals + sidecars + quarantine | plan **20–40 TB** + Glacier lifecycle |

Current POC proof (order of magnitude): tens of seconds, not hours. Scale is an ops/fleet problem, not a missing adapter interface.

## Recommended mix

| Slice | Share | Why |
|-------|-------|-----|
| Bonafide open corpora (CV, FLEURS, Indic, Libri-family) | **40–50%** | Cheap hours; label inherited from `data_class=bonafide` |
| Self-hosted TTS (Bark, Chatterbox, VALL-E-X, MMS when license OK) | **40–50%** | Bulk synthetic diversity on GPU Spot |
| Paid API TTS (ElevenLabs, Deepgram, …) | **5–10%** | Hard cases + unseen-generator coverage; **cost-capped** |

Paid APIs alone cannot fund 100K hours. Treat them as spice.

## Throughput sketch (90-day target)

- ~1,111 hours/day ≈ 4M seconds/day  
- At 5 s/clip ≈ **~800K jobs/day**  
- Needs **hundreds of concurrent GPU workers** + large CPU/API pools  
- Horizontal scale = many `worker.py`-equivalent containers claiming from a shared queue

## Engineering unlock order

1. **`transcript_gen.py`** — LLM batch scripts (banking/OTP/code-switch/emotion), synthetic PII only, similarity gates. **Built** (Claude Haiku). Without continued curriculum runs, job planning for new OSS models starves.  
2. **DynamoDB + SQS** — export the five SQLite tables 1:1 (already designed that way).  
3. **Containerize each adapter** → ECR; **AWS Batch / ECS + GPU Spot** for self-hosted; CPU queues for API + bonafide stream/cache.  
4. **Separate validation workers** — scale QC independently; add ASR/WER later.  
5. **Idempotency** — wire `object_exists` skip on S3; keep deterministic `job_id`.  
6. **Cost controls** — per-source daily budgets, circuit breaker (already in registry), Budgets/Cost Explorer.  
7. **Glue + Athena** over `manifests/` + sidecars for training access.

## Security / monitoring / cost (thin plans)

**Security:** isolated containers per model; no prod creds in images; Secrets Manager for API keys; gated `discovered → approved` before claim; S3 Block Public Access + KMS at scale.  

**Monitoring:** CloudWatch on queue depth, succeed/quarantine rates, per-source circuit trips, GPU util, S3 put errors.  

**Cost model (fill with current prices):**

```text
hours_self_hosted * $/GPU-hour / effective_realtime_factor
+ hours_api * chars_per_hour * $/char
+ storage_TB * $/TB-month
+ egress
```

Revisit monthly; Spot + bonafide share dominate savings.

## What stays the same from the POC

- `Generator.generate() → MetaData` adapter contract  
- `data_class` inherited from source (never guessed per file)  
- Deterministic S3 keys  
- Validate → standardize → quarantine fork  
- Hash-based train/val/test splits in `manifest.py`
