"""Core contract every TTS adapter implements.

Adapters in `c_models.py`, `os_models.py`, `hf_tts_adapter.py`, and
`real_corpus_adapter.py` all subclass `Generator` and return `MetaData`, which
is what lets `worker.py` drive any provider through one code path.

Classes:
    MetaData:  Result of one synthesis — the audio's location, duration, source
        text, and whatever provider-specific fields an adapter attaches. Only
        `src_text`, `s3_path`, and `duration` are contractual (see `req_attr`);
        everything else arrives through **kwargs and is set as an attribute.
    Generator: Abstract base for adapters. A subclass only has to implement
        `generate()`.

This module defines no global variables.
"""
from abc import ABC, abstractmethod
from typing import Optional


class MetaData:
    """One synthesized (or sourced) audio clip and its bookkeeping.

    Attributes:
        req_attr: The field names downstream stages rely on being present.
        src_text: Transcript the audio was generated from.
        s3_path: Destination URI, set once the clip is uploaded.
        duration: Clip length in seconds.

    Adapters commonly also set `local_path`, `model`, `idx`, `voice_id`,
    `voice_type` (0 female / 1 male), and `sample_rate_native`.
    """

    def __init__(self, 
                 src_text : Optional[str] = None,
                 s3_path : Optional[str] = None,
                 duration: Optional[float] = None,
                 **kwargs
                ):
        self.req_attr = ["src_text", "s3_path", "duration"]
        self.src_text = src_text
        self.s3_path = s3_path
        self.duration = duration
        for key, val in kwargs.items():
            setattr(self, key, val)
    def set_metadata_info(self, **kwargs):
        """Attach or overwrite arbitrary fields after construction."""
        # assert "src_text" in kwargs and "s3_path" in kwargs and "duration" in kwargs, f"one of required attributes not present, required attr : {*self.req_attr}"
        for key, val in kwargs.items():
            setattr(self, key, val)
    

class Generator(ABC):
    """Abstract TTS adapter.

    Concrete adapters take provider configuration in `__init__` (voice, model
    name, temp directory) and turn one transcript into one audio file per call.
    """

    @abstractmethod
    def generate(self, **kwargs) -> MetaData:
        """Synthesize one clip and describe it.

        Implementations write audio to disk and return `MetaData` with at least
        `local_path` and `duration` populated; `worker.py` handles upload.
        """
        raise NotImplementedError
