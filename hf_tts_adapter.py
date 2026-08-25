"""HF TTS adapter — thin wrapper around fully automatic resolution.

No per-model hand backends. All wiring happens in hf_tts_solver.resolve_tts_backend:
  cached recipe → transformers pipeline → generic Auto* → LLM+README recipe (probed)
  → the same recipe re-run inside a per-model isolated venv.

Classes:
    HuggingFaceTTS: Generator for any Hub TTS id. Resolves a backend lazily on
        the first `generate()` call and reuses it for the rest of the process,
        so a model is loaded once per worker rather than once per job.

Global variables:
    HF_TTS_REGISTRY: Adapter name -> class, filled by `@register_hf_tts`. Holds
        the single `hf_tts` entry, which `worker.py` uses for every Hub model.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

from base import Generator, MetaData
from hf_tts_solver import clear_solve_fail, resolve_tts_backend

HF_TTS_REGISTRY: Dict[str, type] = {}


def register_hf_tts(name: str):
    """Class decorator that files an adapter under `name` in HF_TTS_REGISTRY."""
    def deco(cls):
        HF_TTS_REGISTRY[name] = cls
        return cls
    return deco


def clear_load_fail(hf_model_id: Optional[str] = None, *, drop_runtime: bool = False) -> None:
    """Forget a cached resolution failure so the next run retries the model.

    Kept as a back-compat alias for `hf_tts_solver.clear_solve_fail`;
    `drop_runtime` is accepted but no longer meaningful.
    """
    clear_solve_fail(hf_model_id)


@register_hf_tts("hf_tts")
class HuggingFaceTTS(Generator):
    """Any Hub TTS model: auto-discover how to speak, then synthesize."""

    def __init__(
        self,
        tmp_save_dir: str = "/tmp",
        voice_id: str = "default",
        hf_model_id: Optional[str] = None,
        model_name: Optional[str] = None,
        language: str = "Auto",
        *args,
        **kwargs,
    ):
        self.tmp_dir = tmp_save_dir
        self.voice_id = voice_id or "default"
        self.voice_type = -1
        self.language = language or "Auto"
        self.hf_model_id = (
            hf_model_id
            or model_name
            or kwargs.get("hf_model_id")
            or os.getenv("HF_TTS_MODEL")
        )
        if not self.hf_model_id or self.hf_model_id in ("hf_tts", "default"):
            raise ValueError(
                "hf_tts requires a Hugging Face model id (e.g. org/model-name)"
            )
    def _ensure_backend(self):
        """Resolve the backend, deferring entirely to resolve_tts_backend's own
        cache rather than keeping a second one on the instance. A local
        `self._backend is None` memo would go stale the moment
        MAX_WARM_TTS_BACKENDS evicts this model from hf_tts_solver._RESOLVED —
        it would keep handing out a closed subprocess (isolated_recipe kind)
        or silently double the GPU footprint by letting a fresh resolve
        happen alongside the still-referenced old one (in-process kinds).
        resolve_tts_backend's own dict lookup is a cheap lock+get when nothing
        changed, so there's no real cost to asking every call.
        """
        backend = resolve_tts_backend(self.hf_model_id)
        print(f"  [hf_tts] using backend kind={backend.get('kind')}")
        return backend

    def generate(self, transcript: str, idx) -> MetaData:
        """Synthesize one clip, reading duration and rate back off the WAV."""
        backend = self._ensure_backend()
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        os.makedirs(self.tmp_dir, exist_ok=True)
        try:
            sr = backend["synthesize"](
                backend["runtime"],
                transcript,
                out_path,
                voice_id=self.voice_id or "default",
                language=self.language or "Auto",
            )
        except Exception as exc:
            raise RuntimeError(
                f"HF TTS synthesis failed for {self.hf_model_id} "
                f"(kind={backend.get('kind')}): {exc}"
            ) from exc

        if not os.path.isfile(out_path):
            alt = out_path.replace(".wav", "_0.wav")
            if os.path.isfile(alt):
                out_path = alt
            else:
                raise RuntimeError("backend did not write output WAV")

        import soundfile as sf

        data, file_sr = sf.read(out_path)
        duration = round(len(data) / float(file_sr or sr or 1), 3)
        return MetaData(
            src_text=transcript,
            s3_path=None,
            duration=duration,
            local_path=out_path,
            model=self.hf_model_id,
            idx=idx,
            voice_id=self.voice_id,
            voice_type=self.voice_type,
            sample_rate_native=int(file_sr or sr or 0),
        )
