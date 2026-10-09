"""Transcript sources for the Hindi profile: published corpora only, mixed per register.

The 84-model run drew each pool from one corpus at a time and fell back down a
chain. A Hindi-only run has the opposite problem: one language, ~9 M words, and
a dataset whose value depends on how *varied* the text is. So each register
here is a weighted interleave (`kind="mix"`) of several corpora, and the
register set itself is wider than the default five — it includes spoken Hindi,
which the default registers have no slot for:

    conversational  IndicVoices extempore/conversation transcripts (districts
                    across India, ~100 task domains), Rural Women ASR, Lahaja
                    (speakers whose first language is not Hindi), movie
                    subtitles (OpenSubtitles, OPUS-100)
    read_speech     IndicVoices read prompts, Kathbath, FLEURS, IndicTTS
    radio_news      Shrutilipi — All India Radio news bulletins
    news            IndicHeadlineGeneration articles, Samanantar (news/PIB
                    press releases), Sangraha
    wikipedia       Hindi Wikipedia, IndicQuestionGeneration paragraphs
    literature      Premchand's stories, Hindi story collections, poetry,
                    Hindi Wikisource
    web             FineWeb-2, IndicCorp v2, mC4-Hindi, Sangraha
    instructional   Aya, Indic-Instruct (Dolly)

The spoken corpora live in the operator's Azure container under
`real/hindi_raw/` (mirrored from the Hub/OpenSLR). Only their text columns are
read: parquet files are opened over HTTP range requests and projected to the
transcript column, so a 500 MB shard costs a few hundred kilobytes. Shrutilipi
is stored as Arrow streams with the audio inline, which cannot be projected, so
a bounded number of shards is streamed whole.

Nothing here generates text. Speech-corpus transcripts carry annotation —
`<noise>`, `[English gloss]`, `{unclear}` — which is removed before the text
reaches the segmenter, because the generic cleaner strips brackets but would
keep the word inside them and the TTS would read "noise" aloud.

Global variables:
    REGISTERS: register -> fraction of each model's words (also written to
        `config_hindi/registers.json`).
"""
from __future__ import annotations

import io
import json
import os
import random
import re
import tarfile
from pathlib import Path
from typing import Iterator, Optional

from axory.config import settings
from axory.logging_setup import get_logger
from axory.transcripts.sources import CorpusSource

log = get_logger("axory.transcripts.hindi_sources")

RAW = "real/hindi_raw"
_CACHE = Path(os.getenv("AXORY_RAW_CACHE", "/var/tmp/axory/raw"))
_SEED = 20261007

REGISTERS: dict[str, float] = {
    "conversational": 0.20,
    "read_speech": 0.08,
    "radio_news": 0.10,
    "news": 0.12,
    "wikipedia": 0.15,
    "literature": 0.07,
    "web": 0.20,
    "instructional": 0.08,
}


def _opts(**kw) -> tuple:
    return tuple(sorted(kw.items()))


# Shortest utterance worth a clip. Written text yields headline and index
# fragments ("क्या है सीडिंग", "इतिहास तिमिरनाशक 2") that read as noise; spoken
# corpora get a lower bar because short turns are what conversation sounds like.
MIN_WORDS_WRITTEN = 5
MIN_WORDS_SPOKEN = 4


def _hf(label: str, dataset: str, config: Optional[str], *, split: str = "train",
        fields: tuple[str, ...] = ("text",), shuffle: int = 20_000,
        fallback: bool = False, min_words: int = MIN_WORDS_WRITTEN,
        min_doc_chars: int = 0) -> CorpusSource:
    return CorpusSource(label=label, dataset=dataset, config=config, split=split,
                        text_fields=fields, shuffle_buffer=shuffle, is_fallback=fallback,
                        options=_opts(min_words=min_words, min_doc_chars=min_doc_chars))


def _azure_parquet(label: str, prefix: str, *, text: str = "text", group: str = "",
                   where: Optional[dict] = None,
                   min_words: int = MIN_WORDS_SPOKEN) -> CorpusSource:
    return CorpusSource(
        label=label, dataset=f"{RAW}/{prefix}", kind="azure_parquet",
        text_fields=(text,),
        options=_opts(group=group, where=json.dumps(where or {}, sort_keys=True),
                      min_words=min_words),
    )


def _mix(label: str, *weighted: tuple[CorpusSource, float]) -> CorpusSource:
    return CorpusSource(
        label=label, dataset=label, kind="mix",
        parts=tuple(s for s, _ in weighted), weights=tuple(w for _, w in weighted),
    )


# ---------------------------------------------------------------------------
# Source definitions
# ---------------------------------------------------------------------------

_INDICVOICES_SPONT = _azure_parquet(
    "indicvoices", "indicvoices_hindi/hindi/", group="speaker_id",
    where={"scenario": ["Extempore", "Conversation"]},
)
_INDICVOICES_READ = _azure_parquet(
    "indicvoices_read", "indicvoices_hindi/hindi/", group="speaker_id",
    where={"scenario": ["Read"]},
)
_RURAL_WOMEN = _azure_parquet("rural_women_asr", "rural_women_asr_v2_hindi/data/",
                              group="speaker_id")
_LAHAJA = _azure_parquet("lahaja", "lahaja/data/", group="sp_id")
_INDICTTS = _azure_parquet("indictts", "indictts_hindi/data/")
_SHRUTILIPI = CorpusSource(
    label="shrutilipi", dataset=f"{RAW}/shrutilipi_hindi/hindi/", kind="azure_arrow",
    options=_opts(max_files=60),
)
_KATHBATH = CorpusSource(
    label="kathbath", dataset=f"{RAW}/kathbath_hindi/transcripts_n2w_all_langs.tar",
    kind="azure_kathbath",
)
_FLEURS = CorpusSource(
    label="fleurs", dataset=f"{RAW}/fleurs_hi_in/data/hi_in/", kind="azure_fleurs",
)

_OPENSUBTITLES = _hf("opensubtitles", "sentence-transformers/parallel-sentences-opensubtitles",
                     "en-hi", fields=("non_english",), min_words=MIN_WORDS_SPOKEN)
_OPUS100 = _hf("opus100", "Helsinki-NLP/opus-100", "en-hi", fields=("translation",),
               min_words=MIN_WORDS_SPOKEN)
_WIKIPEDIA = _hf("wikipedia", "wikimedia/wikipedia", "20231101.hi")
_INDICQG = _hf("indic_qg", "ai4bharat/IndicQuestionGeneration", "hi", fields=("context",))
_PREMCHAND = _hf("premchand_stories", "s1hikha/premchand-148-stories-dataset", None,
                 shuffle=500)
_STORY_NEWS = _hf("hindi_story_news", "Threatthriver/Hindi-story-news", None,
                  fields=("paragraphs",), shuffle=2_000)
_POETRY_A = _hf("hindi_poetry", "ReySajju742/Hindi-Poetry-Dataset", None,
                fields=("content",), shuffle=2_000, min_words=MIN_WORDS_SPOKEN)
_POETRY_B = _hf("hindi_poems", "Sourabh2/Hindi_Poems", None, fields=("Poem Text",),
                shuffle=1_000, min_words=MIN_WORDS_SPOKEN)
# Index, title and table-of-contents pages are short; the prose is not. The
# 2023-12 Hindi dump is small (3.5k pages), so it is only a minor part.
_WIKISOURCE = _hf("wikisource", "wikimedia/wikisource", "20231201.hi", shuffle=2_000,
                  min_doc_chars=1_500)
_HEADLINES = _hf("indic_headline", "ai4bharat/IndicHeadlineGeneration", "hi",
                 fields=("input",))
_SAMANANTAR = _hf("samanantar", "ai4bharat/samanantar", "hi", fields=("tgt",))
_SANGRAHA = _hf("sangraha", "ai4bharat/sangraha", "verified", split="hin")
_FINEWEB2 = _hf("fineweb2", "HuggingFaceFW/fineweb-2", "hin_Deva")
_INDICCORP = _hf("indiccorp_v2", "ai4bharat/IndicCorpV2", "indiccorp_v2", split="hin_Deva")
_MC4 = _hf("mc4_hindi", "zicsx/mC4-Hindi-Cleaned-3.0", None)
_AYA = _hf("aya", "CohereForAI/aya_collection_language_split", "hindi", fields=("inputs",))
_DOLLY = _hf("indic_instruct_dolly", "ai4bharat/indic-instruct-data-v0.1", "dolly",
             split="hi", fields=("context", "response"))

_CHAINS: dict[str, list[CorpusSource]] = {
    "conversational": [
        _mix("conversational", (_INDICVOICES_SPONT, 0.45), (_RURAL_WOMEN, 0.12),
             (_LAHAJA, 0.08), (_OPENSUBTITLES, 0.25), (_OPUS100, 0.10)),
        _OPENSUBTITLES, _INDICVOICES_SPONT,
    ],
    "read_speech": [
        _mix("read_speech", (_INDICVOICES_READ, 0.40), (_KATHBATH, 0.40),
             (_FLEURS, 0.08), (_INDICTTS, 0.12)),
        _INDICVOICES_READ,
    ],
    "radio_news": [_SHRUTILIPI, _HEADLINES],
    "news": [
        _mix("news", (_HEADLINES, 0.60), (_SAMANANTAR, 0.40)),
        _SAMANANTAR,
    ],
    "wikipedia": [_mix("wikipedia", (_WIKIPEDIA, 0.85), (_INDICQG, 0.15)), _WIKIPEDIA],
    "literature": [
        _mix("literature", (_PREMCHAND, 0.55), (_STORY_NEWS, 0.25), (_POETRY_A, 0.08),
             (_POETRY_B, 0.04), (_WIKISOURCE, 0.08)),
        _STORY_NEWS, _SANGRAHA,
    ],
    "web": [
        _mix("web", (_FINEWEB2, 0.40), (_INDICCORP, 0.30), (_MC4, 0.15), (_SANGRAHA, 0.15)),
        _FINEWEB2,
    ],
    "instructional": [_mix("instructional", (_AYA, 0.70), (_DOLLY, 0.30)), _AYA],
}


def chain_for(register: str) -> list[CorpusSource]:
    return list(_CHAINS[register])


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

# `<noise>`, `<umm>`, `<Persistent-noise-start>`, `[English gloss]`, `{x}`,
# `(unclear)` and the `--` / `##` markers some corpora use for false starts.
_ANNOTATION = re.compile(r"<[^>]*>|\[[^\]]*\]|\{[^}]*\}|\([^)]*\)|#+|-{2,}")
_SPACES = re.compile(r"\s+")


def clean_annotation(text: str) -> str:
    return _SPACES.sub(" ", _ANNOTATION.sub(" ", text or "")).strip()


def _blob_url(key: str) -> str:
    if not settings.azure_account or not settings.azure_sas_token:
        raise RuntimeError("Azure credentials are needed for the Hindi speech corpora")
    return (f"https://{settings.azure_account}.blob.core.windows.net/"
            f"{settings.bucket}/{key}?{settings.azure_sas_token}")


def _list(prefix: str, suffix: str) -> list[str]:
    from axory import s3io

    keys = [k for k in s3io.list_keys(settings.bucket, prefix) if k.endswith(suffix)]
    random.Random(f"{_SEED}:{prefix}").shuffle(keys)
    return keys


def _http_fs():
    import fsspec

    return fsspec.filesystem("http", block_size=2**20)


def _iter_parquet(source: CorpusSource) -> Iterator[str]:
    """Text column(s) of every shard under a prefix, in a seeded shuffled order.

    Rows from one speaker sit together in these corpora, and each consecutive
    run of a speaker's segments is joined with a danda into one document so the
    packer can combine a speaker's short segments into a coherent clip. Up to
    four shards are read round-robin by row group, so neighbouring pool lines —
    which go to the same model — come from different speakers and regions.
    """
    import pyarrow.parquet as pq

    text_col = source.text_fields[0]
    group_col = source.option("group") or ""
    where = json.loads(source.option("where") or "{}")
    columns = [text_col] + ([group_col] if group_col else []) + list(where)
    columns = list(dict.fromkeys(columns))
    fs = _http_fs()
    keys = _list(source.dataset, ".parquet")
    if not keys:
        raise FileNotFoundError(f"no parquet under {source.dataset}")

    def shard(key: str) -> Iterator[list[dict]]:
        with fs.open(_blob_url(key), "rb") as handle:
            pf = pq.ParquetFile(handle)
            for rg in range(pf.num_row_groups):
                yield pf.read_row_group(rg, columns=columns).to_pylist()

    def documents(rows: list[dict]) -> Iterator[str]:
        current_key, buffer = object(), []
        for row in rows:
            if any(str(row.get(col)) not in allowed for col, allowed in where.items()):
                continue
            text = clean_annotation(str(row.get(text_col) or ""))
            if not text:
                continue
            key = row.get(group_col) if group_col else object()
            if key != current_key and buffer:
                yield "। ".join(buffer) + "।"
                buffer = []
            current_key = key
            buffer.append(text.rstrip("।. "))
            if len(buffer) >= 12:
                yield "। ".join(buffer) + "।"
                buffer = []
        if buffer:
            yield "। ".join(buffer) + "।"

    pending = list(keys)
    active: list[Iterator[list[dict]]] = []
    while pending or active:
        while pending and len(active) < 4:
            active.append(shard(pending.pop()))
        for it in list(active):
            try:
                rows = next(it)
            except StopIteration:
                active.remove(it)
                continue
            except Exception as exc:
                log.warning("%s: shard read failed (%s); skipping it", source.label, exc)
                active.remove(it)
                continue
            yield from documents(rows)


def _iter_arrow(source: CorpusSource) -> Iterator[str]:
    """Text of HF `save_to_disk` Arrow-stream shards, streamed whole."""
    import pyarrow as pa

    fs = _http_fs()
    max_files = int(source.option("max_files") or 0)
    keys = _list(source.dataset, ".arrow")
    if max_files:
        keys = keys[:max_files]
    for key in keys:
        try:
            with fs.open(_blob_url(key), "rb", block_size=8 * 2**20) as handle:
                reader = pa.ipc.open_stream(handle)
                for batch in reader:
                    for text in batch.column("text").to_pylist():
                        text = clean_annotation(text or "")
                        if text:
                            yield text if text.endswith(("।", ".", "?", "!")) else text + "।"
        except Exception as exc:
            log.warning("%s: %s failed (%s); next shard", source.label, key, exc)


def _cached(key: str) -> Path:
    local = _CACHE / key.replace("/", "__")
    if not local.is_file():
        from axory import s3io

        local.parent.mkdir(parents=True, exist_ok=True)
        s3io.with_retry(s3io.download, settings.bucket, key, local)
    return local


def _iter_kathbath(source: CorpusSource) -> Iterator[str]:
    """Kathbath's Hindi transcripts (sentences read by ~1,200 speakers), deduplicated."""
    seen: set[str] = set()
    lines: list[str] = []
    with tarfile.open(_cached(source.dataset)) as tar:
        for member in tar:
            if "/hindi/" not in member.name or not member.name.endswith(".txt"):
                continue
            for raw in tar.extractfile(member).read().decode("utf-8", "replace").splitlines():
                text = clean_annotation(raw.split("\t", 1)[-1])
                if text and text not in seen:
                    seen.add(text)
                    lines.append(text)
    random.Random(_SEED).shuffle(lines)
    for text in lines:
        yield text + "।"


def _iter_fleurs(source: CorpusSource) -> Iterator[str]:
    seen: set[str] = set()
    for split in ("train", "dev", "test"):
        path = _cached(f"{source.dataset}{split}.tsv")
        for raw in path.read_text(encoding="utf-8").splitlines():
            cols = raw.split("\t")
            if len(cols) > 2 and cols[2] not in seen:
                seen.add(cols[2])
                yield cols[2]


_READERS = {
    "azure_parquet": _iter_parquet,
    "azure_arrow": _iter_arrow,
    "azure_kathbath": _iter_kathbath,
    "azure_fleurs": _iter_fleurs,
}


def iter_texts(source: CorpusSource, token: str = "") -> Iterator[str]:
    if source.kind == "mix":
        raise TypeError("mix sources are interleaved by pools._drain, not read directly")
    reader = _READERS.get(source.kind)
    if reader is None:
        raise ValueError(f"unknown source kind {source.kind!r}")
    yield from reader(source)
