# Dataset strategy (Fake + Real audio)

This document maps the product brief to pipeline commands and artifacts.

## Synthetic fake audio (Datasets A / B / C)

| Brief name | CLI `--dataset-variant` | Content |
|------------|-------------------------|---------|
| Dataset A – near-silent | `near_silent` | Non-lexical hums/fillers |
| Dataset B – normal | `normal` | Banking/support conversational scripts |
| Dataset C – hybrid | `hybrid` | Mix controlled by `--hybrid-ratio` (default 0.5) |

```powershell
python -m pipeline run bark --samples 100 --dataset-variant near_silent
python -m pipeline run bark --samples 100 --dataset-variant hybrid --hybrid-ratio 0.3
```

## Transcript sharing (Options 1 / 2 / 3)

| Brief option | CLI `--share-mode` | Notes |
|--------------|-------------------|-------|
| Same transcript across models | `shared` | Default |
| Different transcripts per model | `unique` | Needs larger transcript pool |
| Hybrid 50/50 (recommended) | `mixed` | Use `--share-ratio 0.5` |

```powershell
python -m pipeline run api --samples 50 --share-mode mixed --share-ratio 0.5
```

## Language balancing (brief §4)

Equal samples per language within each source run:

```powershell
python -m pipeline run elevenlabs --samples 120 --languages en,hi
```

Bonafide HF streams use the same `--languages` flag on `run librispeech`, `run mls`, etc.

## Full experiment matrix

Runs all variant × share-mode cells and writes a ledger under `manifests/matrix_runs/`:

```powershell
python -m pipeline matrix bark --samples 20 --languages en
```

## Real / bonafide audio

| Source | Command |
|--------|---------|
| LibriSpeech clean | `python -m pipeline run librispeech` |
| MLS English | `python -m pipeline run mls` |
| Common Voice EN | `python -m pipeline run common-voice-en` |
| Common Voice HI | `python -m pipeline run common-voice` |
| FLEURS HI | `python -m pipeline run fleurs` |
| VoxCeleb1 (HF) | `python -m pipeline run voxceleb` |
| Consented ingest | `python -m pipeline run ingest` |

Natural noise, telephone codecs, and reverberation are retained — no artificial augmentation in v1.

### Consented ingest manifest

Set `INGEST_MANIFEST_CSV` to a CSV with:

- `uri` — local path or https URL
- `license` — SPDX or internal label
- `consent_id` — required
- `language` — e.g. `en`
- `source_channel` — e.g. `podcast`, `youtube`, `enterprise`
- `channel_type` (optional) — `telephone`, `voip`, `studio`, `unknown`

See `config/ingest_manifest.example.csv`.

## Train / validation / test splits

Two strategies coexist:

1. **Hash split** (`manifests/hash/*.jsonl`) — deterministic 80/10/10 from `sample_id`
2. **Held-out TTS sources** (`manifests/held_out_source/*.jsonl`) — operator config in `config/held_out_sources.json`

```powershell
python -m pipeline manifest --split-strategy both
```

Edit `config/held_out_sources.json` before evaluating unseen-TTS generalization.

## Evaluation report

```powershell
python -m pipeline eval-report
```

Produces JSON + CSV under `manifests/eval_reports/` with counts per:

`split_strategy × split × dataset_variant × transcript_share_mode × language × data_class`

Includes sanity warnings (language imbalance, held-out leakage, near-silent quarantine rate).

## Explicit non-goals (v1)

- Speaker / accent / duration balancing
- In-repo YouTube scraping
- Artificial noise augmentation
- Training the detector (exports only)
