# Hindi run — handoff

A Hindi-only profile of the axory pipeline: 40 open-source Hindi TTS models → FLAC clips + `metadata.csv` in **Azure Blob** (`detectifai-data/fake/v1/hi/<model>/`), the same layout as the S3 bucket.

## Result of the first pass (finished 2026-10-09)

- **396.25 audio-hours** from 39 models, 297,887 clips uploaded. 7,661 clips that failed the quality gates went to `fake/v1/_rejected/hi/` with their reasons.
- Every model reached 40% of its 1000 h plan. Voxtral-TTS failed at load in production (its env could not install packages); it is worth little for Hindi anyway (2 voices, high rejection in smoke).
- Per-model hours: `AXORY_PROFILE=hindi ./axory-cli status`.

## What was built

| Area | Change |
|---|---|
| **Azure storage** | `axory/s3io.py` has S3 and Azure backends behind the same API; `AXORY_STORAGE=azure`. The bucket name is the container name, keys are unchanged. Credentials come from `AZURE_STORAGE_ACCOUNT` / `AZURE_STORAGE_SAS_TOKEN`, falling back to `~/.azure_sas_info`. The write scope is still enforced (`fake/` only). The SAS cannot delete, so the access probe overwrites one fixed key (`fake/v1/_axory_probe/test.txt`). |
| **Profiles** | `AXORY_PROFILE=hindi` keeps all state in `config_hindi/` and `work/hindi/` (plan, ledger, pools, refs). Weights and venvs are shared. The allocation comes from JSON instead of the xlsx. Clip names carry a `hindi` tag (`<model>_hi_hindi_<register>_<seq>.flac`) so they never overwrite existing clips. |
| **Transcripts** | `axory/transcripts/hindi_sources.py` defines 8 registers, each a weighted mix of published corpora: conversational (IndicVoices, Rural Women, Lahaja, subtitles), read speech (Kathbath, IndicVoices read prompts, FLEURS, IndicTTS), radio news (Shrutilipi/AIR), news, Wikipedia, literature (Premchand, poetry), web (FineWeb-2, IndicCorp v2, mC4, Sangraha), and instructional (Aya, Indic-Instruct). The Azure speech corpora under `real/hindi_raw/` are read text-column-only. No LLM-written text. |
| **Reference speakers** | `axory/refpool.py` / `axory-cli refpool` build 2,500 real clips from 1,918 Hindi speakers (IndicVoices, Lahaja, FLEURS), filtered by SNR and gender-balanced. Each cloning model rotates through 150 of them (`AXORY_REF_CLIPS_PER_LANGUAGE`). |
| **Voices** | Preset-voice models rotate through every voice listed under `voices` in the catalog. Before this, every clip from such a model used its default voice. |
| **Recipes** | 27 new recipes in `axory/recipes/`, and the existing Kokoro, Piper, Supertonic, Chatterbox (now V3 + Hindi finetune), Orpheus and VibeVoice recipes extended for Hindi. Shared batched LLM+SNAC code is in `axory/recipe_support/snac_lm.py`. A recipe can declare `NOT_ON_HUB = True` for weights that are not on the Hub. |
| **Model choice & hours** | `config_hindi/models.json` records each verified model (Whisper CER, speed, voices). `tools/hindi_allocation.py` turns it into the catalog and allocation, weighting Hindi-native and many-voice models up and capping slow models' GPU share. |
| **Throughput** | The smoke ladder picks instances × batch per model (`config_hindi/smoke_report.json`). `tools/hindi_lanes.py` splits the models into 2 concurrent lanes balanced by GPU time. Uploads use 32 threads per lane, and clips and weights are deleted once uploaded. |
| **Unattended running** | `scripts/run_hindi.sh` supervises one lane: it retries forever with backoff and resumes from the ledger. `scripts/hindi_watchdog.sh` keeps the lanes and the ntfy heartbeat alive. Alerts go to `AXORY_NTFY_TOPIC` (progress every 3 h, crashes, lane completion). MPS is no longer torn down by one lane under the other. |
| **QA tool** | `tools/asr_check.py` scores a clip's Hindi intelligibility (Whisper CER against the input text). |

## How to use

Setup (once): create `.venv` (Python 3.12, torch cu128) and `pip install -r requirements.txt azure-storage-blob openpyxl`. Then create `.env` (gitignored):

```
HF_TOKEN=...                      # accept the gates for indic-parler-tts, IndicF5, indic-speak, Vyom, DhVaani
AXORY_STORAGE=azure
AXORY_REF_BUCKET=detectifai-data
AXORY_REF_PREFIXES=real
AXORY_GPU_COUNT=1
AXORY_REF_CLIPS_PER_LANGUAGE=150
AXORY_UPLOAD_WORKERS=32
AXORY_NTFY_TOPIC=<your topic>
HF_HOME=/var/tmp/axory/hf  UV_CACHE_DIR=/var/tmp/axory/uv  TTS_ENV_DIR=/var/tmp/axory/venvs   # big scratch disk
```

The pipeline, all with `AXORY_PROFILE=hindi` (every step resumes if interrupted):

```bash
export AXORY_PROFILE=hindi
./axory-cli doctor                                   # env, Azure write, GPU, ledger
.venv/bin/python tools/hindi_allocation.py           # catalog + allocation from config_hindi/models.json
./axory-cli plan                                     # freeze the word partition (1000 h)
./axory-cli refpool                                  # reference speakers (already built: work/hindi/refspk)
./axory-cli pools                                    # transcript pools (already built: work/hindi/corpus)
./axory-cli smoke --no-llm                           # best instances/batch per model
.venv/bin/python tools/hindi_allocation.py --speed config_hindi/smoke_report.json --max-gpu-share 0.08
./axory-cli plan
.venv/bin/python tools/hindi_lanes.py --fraction 0.4 --lanes 2
setsid nohup scripts/hindi_watchdog.sh >/dev/null 2>&1 &   # unattended run; watch ntfy
```

**Top up toward 1000 h.** Remove `work/hindi/lanes/*.done`, rerun `tools/hindi_lanes.py --fraction <0.4–1.0>`, and restart the watchdog. Do not re-run `plan` after production clips exist: the frozen word ranges are what keep models from reusing text.

**Stop on purpose.** Run `kill $(cat work/hindi/lanes/watchdog.pid)` first, then kill the `run_hindi.sh` lanes.

**Add a model.** Write a recipe (contract in `axory/recipes/__init__.py`), test it with `tools/try_recipe.py <hub_id> --language hi` plus `tools/asr_check.py`, then add an entry to `config_hindi/models.json`.

## Gotchas

- The SAS token has no delete permission, so a wrong upload cannot be removed from code. Two probe blobs remain under `fake/v1/_axory_probe/`.
- The Shrutilipi (radio news) pool is slow to build: it streams whole Arrow shards from Azure.
- Do not `pkill -f` with a pattern that also appears in your own command line; it kills the shell running it.
