"""Consent-gated ingest for podcasts, YouTube, telephone, and enterprise audio.

Operators supply a CSV manifest — no in-repo scraper. Each row must include
consent metadata before the pipeline will ingest it.

Required CSV columns:
  uri, license, consent_id, language, source_channel
Optional:
  channel_type (telephone|voip|studio|podcast|youtube|enterprise|unknown)
  retention_policy, commercial_use_ok
"""
from __future__ import annotations

import csv
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse
from urllib.request import urlretrieve

import numpy as np
from scipy.io.wavfile import write as write_wav

from base import Generator, MetaData

INGEST_REGISTRY: Dict[str, type] = {}


def register_ingest(name: str):
    def deco(cls):
        INGEST_REGISTRY[name] = cls
        return cls
    return deco


def _load_manifest(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uri = (row.get("uri") or "").strip()
            consent_id = (row.get("consent_id") or "").strip()
            if not uri or not consent_id:
                continue
            rows.append({k.strip(): (v or "").strip() for k, v in row.items() if k})
    return rows


def _resolve_local(uri: str, tmp_dir: str) -> str:
    parsed = urlparse(uri)
    if parsed.scheme in ("http", "https"):
        suffix = Path(parsed.path).suffix or ".wav"
        dest = os.path.join(tmp_dir, f"download{suffix}")
        urlretrieve(uri, dest)
        return dest
    if parsed.scheme == "file":
        return parsed.path
    if os.path.isfile(uri):
        return uri
    raise FileNotFoundError(f"cannot resolve ingest uri: {uri}")


@register_ingest("ingest_manifest")
class IngestManifestCorpus(Generator):
    """Pull one clip per job from a consented CSV manifest."""

    def __init__(
        self,
        tmp_save_dir: str = "/tmp",
        manifest_path: Optional[str] = None,
        stream_index: int = 0,
        language_label: str = "unknown",
        *args,
        **kwargs,
    ):
        self.tmp_dir = tmp_save_dir
        self.language_label = language_label
        manifest = manifest_path or os.getenv("INGEST_MANIFEST_CSV", "").strip()
        if not manifest or not os.path.isfile(manifest):
            raise ValueError(
                "INGEST_MANIFEST_CSV must point to a CSV manifest with uri + consent_id"
            )
        self._rows = _load_manifest(manifest)
        if not self._rows:
            raise ValueError(f"no consented rows in manifest {manifest}")
        self._index = int(stream_index)

    def generate(self, idx, transcript: str = None, **kwargs) -> MetaData:
        if self._index >= len(self._rows):
            raise StopIteration("ingest manifest exhausted")
        row = self._rows[self._index]
        self._index += 1

        work = tempfile.mkdtemp(prefix="ingest_")
        try:
            src = _resolve_local(row["uri"], work)
            os.makedirs(self.tmp_dir, exist_ok=True)
            out_path = os.path.join(self.tmp_dir, f"{idx}.wav")
            if src.lower().endswith(".wav"):
                shutil.copyfile(src, out_path)
            else:
                shutil.copyfile(src, out_path)
        finally:
            shutil.rmtree(work, ignore_errors=True)

        import soundfile as sf

        data, sr = sf.read(out_path)
        duration = round(len(data) / float(sr or 1), 3)
        lang = row.get("language") or self.language_label
        return MetaData(
            src_text=transcript or row.get("transcript") or "",
            s3_path=None,
            duration=duration,
            local_path=out_path,
            model=row.get("source_channel") or "ingest_manifest",
            idx=idx,
            voice_id=row.get("channel_type") or "unknown",
            voice_type=-1,
            language=lang,
            sample_rate_native=int(sr),
            consent_id=row.get("consent_id"),
            license_name=row.get("license"),
            retention_policy=row.get("retention_policy"),
            channel_type=row.get("channel_type") or "unknown",
        )
