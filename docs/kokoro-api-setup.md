# Kokoro OSS TTS — get keys & run

Kokoro is **open-source** (Apache-2.0). You do **not** buy a Kokoro API key from a vendor.
You run our local server; the pipeline calls it like Deepgram.

## Keys / tokens you need

### 1) Hugging Face token (recommended — downloads model weights)

1. Open: https://huggingface.co/settings/tokens  
2. Create a token (read access is enough)  
3. Put in `.env`:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxx
```

Model page (accept any prompts if shown): https://huggingface.co/hexgrad/Kokoro-82M  

### 2) Optional local API key (your own password for the Kokoro server)

If you set this, workers must send the same value:

```env
KOKORO_API_KEY=pick-any-secret-string
KOKORO_API_URL=http://127.0.0.1:8000/v1/tts
```

If `KOKORO_API_KEY` is empty, the server stays open on localhost (fine for a single PC).

### 3) Already required for the rest of the pipeline

```env
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=ap-south-1
S3_BUCKET_URI=s3://dataset-demo-bucket-26
```

---

## Install & start the Kokoro API (one-time)

```bash
# from repo root, venv on
pip install -r requirements-kokoro.txt

# Windows: install espeak-ng if synthesis fails
#   https://github.com/espeak-ng/espeak-ng/releases

python -m tts_servers.kokoro_server
```

Leave that terminal open. Check:

```bash
curl http://127.0.0.1:8000/health
```

---

## Run through your dataset pipeline

```bash
# with Kokoro server already running:
python -m pipeline run kokoro
```

Workers call `KOKORO_API_URL` with voice ids like `af_heart`, `am_michael` (see `voice_ids.KOKORO_VOICE_MAP`).
