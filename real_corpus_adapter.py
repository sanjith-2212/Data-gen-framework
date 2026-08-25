"""Real (bonafide) speech pulled from open corpora via Hugging Face `datasets`
streaming — nothing is bulk-downloaded, samples are pulled on demand over HTTP.
Presents the same `Generator.generate() -> MetaData` shape as the TTS adapters in
os_models.py / c_models.py, so worker.py never has to special-case where a sample
came from: it just calls `.generate(...)` either way.

The one real difference: a TTS adapter is handed a transcript and produces audio.
This adapter is handed nothing and produces *both* audio and its own transcript —
`transcript` is accepted only for interface parity and ignored.

Classes:
    HFStreamedCorpus: One open streaming cursor over one (dataset, config,
        split), yielding the next real clip on each `generate()` call.

Global variables:
    REAL_CORPUS_REGISTRY: Adapter name -> Generator subclass, filled by the
        `@register_real_corpus` decorator. Holds the single `hf_streamed`
        entry, which `worker.py` uses to source bonafide audio.
"""
import os
from typing import Dict, Optional

import numpy as np
from scipy.io.wavfile import write as write_wav

from base import Generator, MetaData

REAL_CORPUS_REGISTRY: Dict[str, Generator] = {}


def register_real_corpus(name: str):
    """Class decorator filing a Generator under `name` in REAL_CORPUS_REGISTRY."""
    def decorator(obj: Generator):
        REAL_CORPUS_REGISTRY[name] = obj
        return obj
    return decorator


@register_real_corpus("hf_streamed")
class HFStreamedCorpus(Generator):
    """Generic wrapper over any Hugging Face streaming audio dataset. One instance
    holds one open streaming cursor over one (dataset, config, split) — verified
    sources at this point: mozilla-foundation/common_voice_* (CC0-1.0) and
    google/fleurs (CC-BY-4.0), both commercial-use-clean and streaming-capable.
    """

    def __init__(
        self,
        tmp_save_dir: str = "/tmp",
        hf_dataset: str = None,
        hf_config: Optional[str] = None,
        hf_split: str = "train",
        text_column: str = "sentence",
        language_label: str = "unknown",
        trust_remote_code: bool = False,
        *args,
        **kwargs,
    ):
        from datasets import load_dataset

        if not hf_dataset:
            raise ValueError("hf_dataset is required, e.g. 'mozilla-foundation/common_voice_17_0'")
        self.tmp_dir = tmp_save_dir
        self.language_label = language_label
        self.text_column = text_column
        self._ds_name = hf_dataset

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
        load_kwargs = {
            "path": hf_dataset,
            "name": hf_config,
            "split": hf_split,
            "streaming": True,
        }
        if "common_voice" in (hf_dataset or ""):
            load_kwargs["trust_remote_code"] = True
        if trust_remote_code:
            load_kwargs["trust_remote_code"] = True
        if token:
            load_kwargs["token"] = token

        self._iter = iter(load_dataset(**load_kwargs))

    def generate(self, idx, transcript: str = None, **kwargs) -> MetaData:
        row = next(self._iter)  # StopIteration -> caller treats corpus as exhausted

        audio = row["audio"]
        samples = np.asarray(audio["array"], dtype=np.float64)
        sample_rate = audio["sampling_rate"]
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)

        os.makedirs(self.tmp_dir, exist_ok=True)
        out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
        write_wav(out_path, sample_rate, pcm16)

        text = row.get(self.text_column) or row.get("raw_text") or row.get("transcription") or ""
        speaker_id = row.get("client_id") or row.get("speaker_id") or "unknown"

        return MetaData(
            src_text=text,
            s3_path=None,
            duration=round(len(pcm16) / sample_rate, 3),
            local_path=out_path,
            model=self._ds_name,
            idx=idx,
            voice_id=str(speaker_id),
            voice_type=-1,
            language=self.language_label,
            sample_rate_native=int(sample_rate),
        )
