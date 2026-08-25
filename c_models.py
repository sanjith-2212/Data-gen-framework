"""Adapters for commercial and HTTP-served TTS providers.

Everything here reaches a model over the network rather than loading weights
locally, so credentials come from the environment (loaded from `.env` at import
time) and a missing key fails loudly in `__init__` instead of mid-run.

Classes:
    ElevenLabs:          ElevenLabs API. Needs ELEVENLABS_API_KEY.
    Deepgram:            Deepgram Aura-2. Needs DEEPGRAM_API_KEY.
    OpenAICompatibleTTS: Generic client for any OpenAI-style `/audio/speech` or
        Kokoro-style `/v1/tts` endpoint, including local servers. Request shape
        is auto-detected from the URL unless OPENAI_TTS_STYLE says otherwise.
    Kokoro:              OpenAICompatibleTTS preconfigured for the local server
        in `tts_servers/kokoro_server.py`.

Global variables:
    C_REGISTRY: Adapter name -> Generator subclass, filled by the
        `@register_c_model` decorator and read by `worker.py`.
"""
import os
import numpy as np
from scipy.io.wavfile import write as write_wav
from voice_ids import ELEVENLABS_MODEL_MAP, ELEVENLABS_VOICE_MAP, DEEPGRAM_VOICE_MAP, KOKORO_VOICE_MAP
from base import MetaData, Generator
from typing import Dict
from dotenv import load_dotenv
load_dotenv()
C_REGISTRY : Dict[str, Generator] = {}

def register_c_model(name:str):
    """Class decorator that files a Generator under `name` in C_REGISTRY."""
    def decorator(obj : Generator):
        C_REGISTRY[name] = obj
        return obj
    return decorator

#write c models here

@register_c_model("elevenlabs")
class ElevenLabs(Generator):
    """ElevenLabs hosted TTS.

    A voice can be given three ways, in precedence order: an explicit
    `el_voice_id` (paired with `voice_type`, since gender can't be inferred), a
    friendly `voice_id` looked up in ELEVENLABS_VOICE_MAP, or a raw id passed
    straight through as `voice_id`. Model aliases resolve via
    ELEVENLABS_MODEL_MAP.

    Attributes:
        ELEVENLABS_SAMPLE_RATE: Rate of the returned audio, 44.1 kHz.
    """

    ELEVENLABS_SAMPLE_RATE = 44100  
    def __init__(
        self,
        tmp_save_dir: str = "/tmp",
        voice_id:     str = None,        
        model_name:   str = "eleven_multilingual_v2",
        el_voice_id:  str = None,         
        voice_type:   int = None,        
        accent:       str = "unknown",    
    ):
        from elevenlabs.client import ElevenLabs as _ELClient
        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise EnvironmentError("ELEVENLABS_API_KEY not set in environment / .env")
 
        self.client      = _ELClient(api_key=api_key)
        self.tmp_dir     = tmp_save_dir
        self.voice_id    = voice_id
        self.model_name  = model_name
        self.accent      = accent                              
        self.el_model_id = ELEVENLABS_MODEL_MAP.get(model_name, model_name)
        if el_voice_id is not None:
            self._el_voice_id = el_voice_id
            self._voice_type  = voice_type if voice_type is not None else -1
        elif voice_id and voice_id in ELEVENLABS_VOICE_MAP:
  
            self._el_voice_id, self._voice_type = ELEVENLABS_VOICE_MAP[voice_id]
        else:
      
            self._el_voice_id = voice_id
            self._voice_type  = -1
 
    def generate(self, transcript: str, idx) -> MetaData:
        if not self._el_voice_id:
            raise ValueError("voice_id is required for ElevenLabs.")

        audio_generator = self.client.text_to_speech.convert(
            voice_id=self._el_voice_id,
            text=transcript,
            model_id=self.el_model_id,
            output_format="pcm_44100",
        )
        audio_bytes = b"".join(audio_generator)
        audio_np    = np.frombuffer(audio_bytes, dtype=np.int16)

        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        write_wav(out_path, self.ELEVENLABS_SAMPLE_RATE, audio_np)

        duration = round(len(audio_np) / self.ELEVENLABS_SAMPLE_RATE, 3)

        return MetaData(
            src_text   = transcript,
            s3_path    = None,
            duration   = duration,
            local_path = out_path,
            model      = self.model_name,
            idx        = idx,
            voice_id   = self.voice_id,
            voice_type = self._voice_type,
        )
    
@register_c_model("deepgram")
class Deepgram(Generator):
    """Deepgram Aura-2 hosted TTS.

    Here `voice_id` is the Aura model name itself (`aura-2-asteria-en` and
    friends); gender comes from DEEPGRAM_VOICE_MAP.

    Attributes:
        SAMPLE_RATE: Rate requested from the API, 24 kHz.
    """

    SAMPLE_RATE = 24000
    def __init__(self,tmp_save_dir: str = "/tmp", voice_id:     str = "aura-2-asteria-en", *args, **kwargs,):
        import requests  # noqa: F401 — verify it is installed at init time
        self._requests  = requests
        api_key = os.getenv("DEEPGRAM_API_KEY")
        if not api_key:
            raise EnvironmentError("DEEPGRAM_API_KEY not set in environment / .env")
        self._api_key   = api_key
        self.tmp_dir    = tmp_save_dir
        self.voice_id   = voice_id
        self.voice_type = DEEPGRAM_VOICE_MAP.get(voice_id, -1)
        self._endpoint  = (
            f"https://api.deepgram.com/v1/speak"
            f"?model={voice_id}&encoding=linear16&sample_rate={self.SAMPLE_RATE}"
        )
 
    def generate(self, transcript: str, idx) -> MetaData:
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type":  "application/json",
        }
        resp = self._requests.post(
            self._endpoint,
            headers=headers,
            json={"text": transcript},
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Deepgram API error {resp.status_code}: {resp.text[:200]}"
            )

        audio_np = np.frombuffer(resp.content, dtype=np.int16)
        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        write_wav(out_path, self.SAMPLE_RATE, audio_np)

        duration = round(len(audio_np) / self.SAMPLE_RATE, 3)
        return MetaData(
            src_text   = transcript,
            s3_path    = None,
            duration   = duration,
            local_path = out_path,
            model      = "deepgram",
            idx        = idx,
            voice_id   = self.voice_id,
            voice_type = self.voice_type,
        )


@register_c_model("openai_tts")
class OpenAICompatibleTTS(Generator):
    """Generic HTTP TTS client for OpenAI-compatible or Kokoro-style local servers.

    Env:
      OPENAI_TTS_API_URL   full URL or base (default http://127.0.0.1:8000/v1/tts)
      OPENAI_TTS_API_KEY   optional bearer / X-API-Key
      OPENAI_TTS_STYLE     kokoro | openai_speech  (default: auto from URL)
      OPENAI_TTS_MODEL     model name for openai_speech style
    Per-job overrides via kwargs: api_url, api_key, request_style, tts_model

    Attributes:
        DEFAULT_SAMPLE_RATE: Assumed rate when the response carries no header.
    """

    DEFAULT_SAMPLE_RATE = 24000

    def __init__(
        self,
        tmp_save_dir: str = "/tmp",
        voice_id: str = "default",
        api_url: str = None,
        api_key: str = None,
        request_style: str = None,
        tts_model: str = None,
        *args,
        **kwargs,
    ):
        import requests

        self._requests = requests
        self.tmp_dir = tmp_save_dir
        self.voice_id = voice_id or "default"
        self.voice_type = -1
        self._api_key = (
            api_key
            if api_key is not None
            else (os.getenv("OPENAI_TTS_API_KEY") or os.getenv("KOKORO_API_KEY") or "")
        ).strip()
        self._tts_model = tts_model or os.getenv("OPENAI_TTS_MODEL", "tts-1")
        endpoint = (
            api_url
            or os.getenv("OPENAI_TTS_API_URL")
            or os.getenv("KOKORO_API_URL")
            or "http://127.0.0.1:8000/v1/tts"
        ).rstrip("/")
        style = (request_style or os.getenv("OPENAI_TTS_STYLE") or "").strip().lower()
        if not style:
            style = "openai_speech" if endpoint.endswith("/audio/speech") else "kokoro"
        self._style = style
        # Overridden per-job by worker.py right after construction (this
        # adapter instance is cached and reused across jobs by
        # (source_id, voice_id) — see worker.py::_build_adapter's cache and
        # the requested_speed assignment right after it) — see
        # speed_planning.py for the sampled speed distribution/histogram.
        self.requested_speed = 1.0
        if style == "kokoro" and not endpoint.endswith("/v1/tts"):
            if endpoint.endswith("/v1"):
                endpoint = endpoint + "/tts"
            elif "/v1/tts" not in endpoint and "/audio/speech" not in endpoint:
                endpoint = endpoint.rstrip("/") + "/v1/tts"
        self._endpoint = endpoint

    def generate(self, transcript: str, idx) -> MetaData:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            if self._style == "openai_speech":
                headers["Authorization"] = f"Bearer {self._api_key}"
            else:
                headers["X-API-Key"] = self._api_key
                headers["Authorization"] = f"Bearer {self._api_key}"

        if self._style == "openai_speech":
            # OpenAI's real /audio/speech API documents a 0.25-4.0 speed field;
            # it was never sent before this — omitting it entirely (rather
            # than always sending 1.0) would be indistinguishable from "not
            # requested" downstream, same reasoning as speed_planning.py's
            # SPEED_CAPABLE_ADAPTERS gate.
            payload = {
                "model": self._tts_model,
                "input": transcript,
                "voice": self.voice_id if self.voice_id != "default" else "alloy",
                "response_format": "wav",
                "speed": self.requested_speed,
            }
        else:
            voice = self.voice_id if self.voice_id not in (None, "", "default") else "af_heart"
            payload = {"text": transcript, "voice": voice, "speed": self.requested_speed}

        resp = self._requests.post(
            self._endpoint, headers=headers, json=payload, timeout=180
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"openai_tts API error {resp.status_code}: {resp.text[:300]}"
            )

        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        with open(out_path, "wb") as f:
            f.write(resp.content)

        try:
            import soundfile as sf

            info = sf.info(out_path)
            duration = round(float(info.duration), 3)
            sample_rate = int(info.samplerate)
        except Exception:
            from scipy.io import wavfile

            sample_rate, audio = wavfile.read(out_path)
            duration = round(len(audio) / float(sample_rate), 3)

        return MetaData(
            src_text=transcript,
            s3_path=None,
            duration=duration,
            local_path=out_path,
            model="openai_tts",
            idx=idx,
            voice_id=self.voice_id,
            voice_type=self.voice_type,
            sample_rate_native=sample_rate,
        )


@register_c_model("kokoro")
class Kokoro(OpenAICompatibleTTS):
    """HTTP client for the local Kokoro OSS TTS API (`tts_servers/kokoro_server.py`).

    Pins the Kokoro request style and reads KOKORO_API_URL / KOKORO_API_KEY, so
    callers only choose a voice. Gender comes from KOKORO_VOICE_MAP.
    """

    def __init__(
        self,
        tmp_save_dir: str = "/tmp",
        voice_id: str = "af_heart",
        *args,
        **kwargs,
    ):
        url = (
            kwargs.pop("api_url", None)
            or os.getenv("KOKORO_API_URL")
            or "http://127.0.0.1:8000/v1/tts"
        )
        api_key = kwargs.pop("api_key", None) or os.getenv("KOKORO_API_KEY", "")
        kwargs.pop("request_style", None)
        kwargs.pop("tts_model", None)
        super().__init__(
            tmp_save_dir=tmp_save_dir,
            voice_id=voice_id or "af_heart",
            api_url=url,
            api_key=api_key,
            request_style="kokoro",
            *args,
            **kwargs,
        )
        self.voice_type = KOKORO_VOICE_MAP.get(self.voice_id, -1)
