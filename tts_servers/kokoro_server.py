"""Local Kokoro-82M TTS HTTP API (Apache-2.0 open weights).

Start (from repo root, venv active):
  pip install -r requirements-kokoro.txt
  python -m tts_servers.kokoro_server

Env:
  HF_TOKEN          optional but recommended (Hugging Face download auth)
  KOKORO_API_KEY    if set, clients must send header X-API-Key
  KOKORO_HOST       default 127.0.0.1
  KOKORO_PORT       default 8000
  KOKORO_LANG_CODE  default 'a' (American English)
"""
from __future__ import annotations

import io
import os
from typing import Optional

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

load_dotenv()

HOST = os.getenv("KOKORO_HOST", "127.0.0.1")
PORT = int(os.getenv("KOKORO_PORT", "8000"))
API_KEY = os.getenv("KOKORO_API_KEY", "").strip()
LANG_CODE = os.getenv("KOKORO_LANG_CODE", "a")
SAMPLE_RATE = 24000

app = FastAPI(title="Kokoro OSS TTS API", version="1.0")
_pipeline = None


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    voice: str = Field(default="af_heart", description="Kokoro voice id, e.g. af_heart")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


def _check_key(x_api_key: Optional[str]) -> None:
    if not API_KEY:
        return
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        # Hugging Face hub uses HF_TOKEN / HUGGING_FACE_HUB_TOKEN automatically.
        from kokoro import KPipeline

        _pipeline = KPipeline(lang_code=LANG_CODE)
    return _pipeline


def synthesize(text: str, voice: str, speed: float = 1.0) -> np.ndarray:
    pipeline = _get_pipeline()
    chunks = []
    for _gs, _ps, audio in pipeline(text, voice=voice, speed=speed):
        chunks.append(np.asarray(audio, dtype=np.float32))
    if not chunks:
        raise RuntimeError("Kokoro returned no audio chunks")
    return np.concatenate(chunks)


@app.on_event("startup")
def startup():
    # Fail fast if kokoro isn't installed; model download happens on first synth.
    try:
        from kokoro import KPipeline  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "kokoro package not installed. Run: pip install -r requirements-kokoro.txt"
        ) from exc


@app.get("/health")
def health():
    return {
        "ok": True,
        "model": "hexgrad/Kokoro-82M",
        "lang_code": LANG_CODE,
        "sample_rate": SAMPLE_RATE,
        "auth_required": bool(API_KEY),
    }


@app.get("/v1/voices")
def list_voices(x_api_key: Optional[str] = Header(default=None)):
    _check_key(x_api_key)
    # Keep in sync with voice_ids.KOKORO_VOICE_MAP
    from voice_ids import KOKORO_VOICE_MAP

    return {
        "voices": [
            {"id": name, "gender": "female" if g == 0 else "male"}
            for name, g in KOKORO_VOICE_MAP.items()
        ]
    }


@app.post("/v1/tts")
def tts(req: SpeakRequest, x_api_key: Optional[str] = Header(default=None)):
    _check_key(x_api_key)
    try:
        audio = synthesize(req.text, voice=req.voice, speed=req.speed)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"synthesis failed: {exc}") from exc

    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


def main():
    import uvicorn

    uvicorn.run(
        "tts_servers.kokoro_server:app",
        host=HOST,
        port=PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
