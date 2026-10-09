"""Where each (language, register) pool's text actually comes from.

The operator's constraint is explicit: text is **fetched from published corpora,
never scraped and never generated**. Every source below is a public Hugging Face
dataset, streamed rather than downloaded, because a full-run text budget of 30.6
million words spread over 200 pools would otherwise mean hundreds of gigabytes
on a 250 GB disk.

Each register has an ordered chain. The first source that yields enough clean
text for a language wins; if it is missing or thin, the next takes over — the
operator's rule 6, "if source resolution fails or its thin, rebalance it from
other sources on HF or wikipedia/common voice, but do not scrape". Every
substitution is recorded in the pool row so the final dataset can say honestly
which pools are true news text and which fell back to general web text.

Three practical facts drove the choices here:

* `datasets` 5 removed loading-script support, so `cc_news`, `cc100`, `xlsum`
  and friends can no longer be loaded by ID. Where the Hub has an auto-converted
  parquet branch (`refs/convert/parquet`), `ParquetBranchSource` reads that
  branch directly; where it does not, the dataset is simply not usable and the
  chain moves on.
* `intfloat/multilingual_cc_news` is a CC-100-style release: it covers 157
  languages but omits most high-resource ones (no ar/es/fr/hi/it/ko/nl/pt/tr).
  Those languages get web text instead, flagged as a fallback.
* FineWeb-2 deliberately excludes English (English lives in FineWeb), so the
  English fallback points at a different repository.

Global variables:
    REGISTER_SOURCES: register -> ordered list of source factories.
    FINEWEB2_CONFIG: language -> FineWeb-2 config name.
    AYA_CONFIG: language -> Aya collection config name.
    GUTENBERG_SPLITS: languages Project Gutenberg actually ships.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from axory.logging_setup import get_logger

log = get_logger("axory.transcripts.sources")

WIKIPEDIA_SNAPSHOT = "20231101"
WIKISOURCE_SNAPSHOT = "20231201"

# FineWeb-2 names configs `<iso639-3>_<Script>`. Only the primary script for each
# language is listed: the romanised variants (`hin_Latn`, `tam_Latn`, ...) are
# transliterations, which would be read aloud incorrectly by a native-script TTS.
FINEWEB2_CONFIG: dict[str, str] = {
    "zh": "cmn_Hani", "es": "spa_Latn", "hi": "hin_Deva", "ar": "arb_Arab",
    "fr": "fra_Latn", "bn": "ben_Beng", "pt": "por_Latn", "ru": "rus_Cyrl",
    "ur": "urd_Arab", "id": "ind_Latn", "de": "deu_Latn", "ja": "jpn_Jpan",
    "sw": "swh_Latn", "mr": "mar_Deva", "te": "tel_Telu", "tr": "tur_Latn",
    "ta": "tam_Taml", "vi": "vie_Latn", "ko": "kor_Hang", "it": "ita_Latn",
    "fa": "fas_Arab", "gu": "guj_Gujr", "pl": "pol_Latn", "uk": "ukr_Cyrl",
    "kn": "kan_Knda", "ml": "mal_Mlym", "th": "tha_Thai", "my": "mya_Mymr",
    "nl": "nld_Latn", "pa": "pan_Guru", "ro": "ron_Latn", "el": "ell_Grek",
    "cs": "ces_Latn", "hu": "hun_Latn", "sv": "swe_Latn", "he": "heb_Hebr",
    "fi": "fin_Latn", "da": "dan_Latn", "no": "nob_Latn",
}

MLSUM_LANGUAGES = frozenset({"de", "es", "fr", "ru", "tr"})

GUTENBERG_SPLITS = frozenset(
    {"de", "en", "es", "fr", "it", "nl", "pl", "pt", "ru", "sv", "zh"}
)

# OpenSubtitles pairs are always `en-<other>`; Chinese uses a locale suffix.
OPENSUBTITLES_PAIRS = frozenset({
    "ar", "bg", "ca", "cs", "da", "de", "el", "es", "et", "fa", "fi", "fr",
    "gl", "he", "hi", "hr", "hu", "hy", "id", "it", "ja", "ka", "ko", "lt",
    "lv", "mk", "ms", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sq", "sr",
    "sv", "th", "tr", "uk", "ur", "vi",
})
OPENSUBTITLES_ALIASES = {"zh": "zh_cn"}

# The Aya collection names its configs by English language name, and covers all
# forty of ours — including the four (gu, my, no, pa) that most instructional
# corpora omit entirely.
AYA_CONFIG: dict[str, str] = {
    "en": "english", "zh": "simplified_chinese", "es": "spanish", "hi": "hindi",
    "ar": "standard_arabic", "fr": "french", "bn": "bengali", "pt": "portuguese",
    "ru": "russian", "ur": "urdu", "id": "indonesian", "de": "german",
    "ja": "japanese", "sw": "swahili", "mr": "marathi", "te": "telugu",
    "tr": "turkish", "ta": "tamil", "vi": "vietnamese", "ko": "korean",
    "it": "italian", "fa": "iranian_persian", "gu": "gujarati", "pl": "polish",
    "uk": "ukrainian", "kn": "kannada", "ml": "malayalam", "th": "thai",
    "my": "burmese", "nl": "dutch", "pa": "panjabi", "ro": "romanian",
    "el": "greek", "cs": "czech", "hu": "hungarian", "sv": "swedish",
    "he": "hebrew", "fi": "finnish", "da": "danish", "no": "norwegian_bokmal",
}


@dataclass(frozen=True)
class CorpusSource:
    """One concrete, loadable stream of text.

    `parquet_branch` selects the `refs/convert/parquet` path, used for datasets
    whose original loading script no longer works.
    """

    label: str
    dataset: str
    config: Optional[str] = None
    split: str = "train"
    text_fields: tuple[str, ...] = ("text",)
    parquet_branch: bool = False
    is_fallback: bool = False
    # `hf` streams a Hub dataset. Other kinds are readers in
    # `axory.transcripts.hindi_sources` (Azure-hosted speech corpora, local
    # files) and `mix`, which interleaves `parts` by `weights` so one pool
    # draws from several corpora at once instead of exhausting them in turn.
    kind: str = "hf"
    options: tuple[tuple[str, object], ...] = ()
    parts: tuple["CorpusSource", ...] = ()
    weights: tuple[float, ...] = ()
    # Streaming shuffle buffer for `hf` sources (0 = corpus order). Corpus
    # order is clustered by article or speaker, and consecutive slices go to
    # different models, so without it one model would get one topic.
    shuffle_buffer: int = 0

    def option(self, name: str, default=None):
        return dict(self.options).get(name, default)

    def describe(self) -> str:
        if self.kind == "mix":
            return "mix(" + ",".join(p.label for p in self.parts) + ")"
        parts = [self.dataset]
        if self.config:
            parts.append(self.config)
        if self.split != "train":
            parts.append(self.split)
        return ":".join(parts)


SourceFactory = Callable[[str], Optional[CorpusSource]]


def _wikipedia(language: str) -> Optional[CorpusSource]:
    return CorpusSource(
        label="wikipedia",
        dataset="wikimedia/wikipedia",
        config=f"{WIKIPEDIA_SNAPSHOT}.{language}",
        text_fields=("text",),
    )


def _wikisource(language: str) -> Optional[CorpusSource]:
    return CorpusSource(
        label="wikisource",
        dataset="wikimedia/wikisource",
        config=f"{WIKISOURCE_SNAPSHOT}.{language}",
        text_fields=("text",),
    )


def _gutenberg(language: str) -> Optional[CorpusSource]:
    if language not in GUTENBERG_SPLITS:
        return None
    # Gutenberg ships one split per language rather than one config.
    return CorpusSource(
        label="gutenberg",
        dataset="manu/project_gutenberg",
        config="default",
        split=language,
        text_fields=("text",),
    )


def _opensubtitles(language: str) -> Optional[CorpusSource]:
    if language == "en":
        # English dialogue is the `english` column of any pair.
        return CorpusSource(
            label="opensubtitles",
            dataset="sentence-transformers/parallel-sentences-opensubtitles",
            config="en-es",
            text_fields=("english",),
        )
    code = OPENSUBTITLES_ALIASES.get(language, language)
    if language not in OPENSUBTITLES_PAIRS and language not in OPENSUBTITLES_ALIASES:
        return None
    return CorpusSource(
        label="opensubtitles",
        dataset="sentence-transformers/parallel-sentences-opensubtitles",
        config=f"en-{code}",
        text_fields=("non_english",),
    )


def _opus100(language: str) -> Optional[CorpusSource]:
    if language == "en":
        return None
    # opus-100 config names are alphabetically ordered pairs, so English is
    # sometimes first and sometimes second; the loader tries both.
    pair = f"{language}-en" if language < "en" else f"en-{language}"
    return CorpusSource(
        label="opus100",
        dataset="Helsinki-NLP/opus-100",
        config=pair,
        text_fields=("translation",),
        is_fallback=True,
    )


def _cc_news(language: str) -> Optional[CorpusSource]:
    return CorpusSource(
        label="cc_news",
        dataset="intfloat/multilingual_cc_news",
        config=language,
        text_fields=("maintext", "title"),
        parquet_branch=True,
    )


def _cc_news_en(language: str) -> Optional[CorpusSource]:
    # The multilingual CC-News release is a low-resource set and omits English
    # entirely; this is the English half of the same crawl.
    if language != "en":
        return None
    return CorpusSource(
        label="cc_news_en",
        dataset="vblagoje/cc_news",
        config="plain_text",
        text_fields=("title", "text"),
    )


def _mlsum(language: str) -> Optional[CorpusSource]:
    # MLSUM is newspaper text for five of the high-resource languages the
    # multilingual CC-News release skips. Script-based, so parquet branch only.
    if language not in MLSUM_LANGUAGES:
        return None
    return CorpusSource(
        label="mlsum",
        dataset="reciTAL/mlsum",
        config=language,
        text_fields=("title", "text"),
        parquet_branch=True,
    )


def _wikihow(language: str) -> Optional[CorpusSource]:
    if language != "en":
        return None
    return CorpusSource(
        label="wikihow",
        dataset="gursi26/wikihow-cleaned",
        config="default",
        text_fields=("text",),
    )


# Languages whose Aya split carries the prose in `targets` rather than
# `inputs`. Measured, not guessed: 200 rows per language for all 40 were scored
# with `segment.script_ok`, and Panjabi is the only split where `inputs` is 0%
# in-script — most of its prompts are English translation requests
# ("Translate this sentence to Panjabi: ...") and only the answer is Panjabi.
# Every other language scores 88-100% on `inputs`.
#
# The symptom was a thin pool, not wrong audio: the script filter was already
# throwing the English away, leaving `pa/instructional` with a few dozen rows
# scraped from the minority of prompts that happen to be in Gurmukhi. Reading
# `targets` gets comparable prose (28 words a row against 30) at 100% yield.
# Re-run `work/aya_probe.py` if the dataset is ever revised.
AYA_TARGETS_LANGUAGES = frozenset({"pa"})


def _aya(language: str) -> Optional[CorpusSource]:
    config = AYA_CONFIG.get(language)
    if not config:
        return None
    # `inputs` by default: the `targets` column is mostly terse numbered answer
    # lists ("1. No 2. Yes 3. ..."), which are instructional in origin but read
    # aloud as nonsense. The exceptions above are the splits where taking
    # `inputs` would instead produce audio in the wrong language entirely,
    # which is the worse of the two failures.
    field = "targets" if language in AYA_TARGETS_LANGUAGES else "inputs"
    return CorpusSource(
        label="aya",
        dataset="CohereLabs/aya_collection_language_split",
        config=config,
        text_fields=(field,),
    )


def _fineweb(language: str) -> Optional[CorpusSource]:
    if language == "en":
        # FineWeb-2 is explicitly non-English; English web text is FineWeb.
        return CorpusSource(
            label="fineweb", dataset="HuggingFaceFW/fineweb", config="sample-10BT",
            text_fields=("text",), is_fallback=True,
        )
    config = FINEWEB2_CONFIG.get(language)
    if not config:
        return None
    return CorpusSource(
        label="fineweb2", dataset="HuggingFaceFW/fineweb-2", config=config,
        text_fields=("text",), is_fallback=True,
    )


# Ordered chains. Earlier entries are register-faithful; later ones are honest
# fallbacks that keep a pool from starving, and are marked as such.
REGISTER_SOURCES: dict[str, tuple[SourceFactory, ...]] = {
    "wikipedia": (_wikipedia, _wikisource, _fineweb),
    "books": (_gutenberg, _wikisource, _fineweb, _wikipedia),
    "conversational": (_opensubtitles, _opus100, _fineweb, _wikipedia),
    "news": (_cc_news, _cc_news_en, _mlsum, _fineweb, _wikipedia),
    "instructional": (_wikihow, _aya, _fineweb, _wikipedia),
}


def chain_for(language: str, register: str) -> list[CorpusSource]:
    """The ordered list of sources to try for one pool."""
    from axory.transcripts import hindi_sources

    if language == "hi" and register in hindi_sources.REGISTERS:
        return hindi_sources.chain_for(register)
    factories = REGISTER_SOURCES.get(register)
    if not factories:
        raise KeyError(f"unknown register {register!r}")
    chain: list[CorpusSource] = []
    seen: set[str] = set()
    for factory in factories:
        source = factory(language)
        if source is None:
            continue
        key = source.describe()
        if key in seen:
            continue
        seen.add(key)
        chain.append(source)
    return chain


def iter_texts(source: CorpusSource, token: str = "") -> Iterator[str]:
    """Stream raw text records out of one source.

    Yields plain strings. Multi-field sources are concatenated in field order so
    a news record contributes its headline as well as its body.
    """
    if source.kind != "hf":
        from axory.transcripts import hindi_sources

        yield from hindi_sources.iter_texts(source, token=token)
        return

    from datasets import load_dataset

    kwargs = {"streaming": True, "token": token or None}
    if source.parquet_branch:
        from huggingface_hub import HfApi

        api = HfApi()
        files = api.list_repo_files(
            source.dataset, repo_type="dataset",
            revision="refs/convert/parquet", token=token or None,
        )
        prefix = f"{source.config}/{source.split}/"
        paths = [
            f"hf://datasets/{source.dataset}@refs/convert/parquet/{name}"
            for name in files if name.startswith(prefix) and name.endswith(".parquet")
        ]
        if not paths:
            raise FileNotFoundError(
                f"no parquet files under {prefix} in {source.dataset}"
            )
        dataset = load_dataset("parquet", data_files=paths, split="train", **kwargs)
    else:
        try:
            dataset = load_dataset(source.dataset, source.config, split=source.split, **kwargs)
        except ValueError as exc:
            # opus-100 pair ordering: retry with the halves swapped before giving up.
            if source.config and "-" in source.config and "not found" in str(exc).lower():
                left, _, right = source.config.partition("-")
                dataset = load_dataset(
                    source.dataset, f"{right}-{left}", split=source.split, **kwargs
                )
            else:
                raise

    if source.shuffle_buffer:
        dataset = dataset.shuffle(seed=1234, buffer_size=source.shuffle_buffer)

    min_chars = int(source.option("min_doc_chars") or 0)
    for row in dataset:
        parts: list[str] = []
        for field in source.text_fields:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                parts.append(value)
            elif isinstance(value, dict):
                # opus-100 stores {"en": ..., "<lang>": ...} under `translation`.
                for key, text in value.items():
                    if key != "en" and isinstance(text, str) and text.strip():
                        parts.append(text)
        if parts:
            document = "\n".join(parts)
            if len(document) >= min_chars:
                yield document
