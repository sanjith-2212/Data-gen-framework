"""Turn raw corpus documents into clean, TTS-sized utterances.

Two jobs, both of which the earlier probing showed are non-optional:

1. **Sanity-filter by script.** Streaming `wikisource:ta` returned an English
   sentence as its very first row — multilingual corpora leak. A Tamil model fed
   English text produces garbage audio labelled Tamil, which quietly poisons the
   dataset. Every candidate is checked against the writing system its language
   is actually written in.

2. **Segment and pack to the operator's clip shape** — "on average let is be 5
   seconds the length of a clip, no need for 20 sec clips, at max go up to 11
   seconds". At 150 wpm that is ~12.5 words on average and ~27 words absolute.
   Sentences are split on the terminators each script really uses (Devanagari
   danda, Arabic question mark, ideographic full stop, Burmese `pucchapiap`),
   then packed greedily so short sentences combine instead of producing a flood
   of one-second clips.

Languages written without spaces (Chinese, Japanese, Thai, Burmese) have no word
tokens to count, so their length is measured in characters and converted with a
per-language ratio calibrated to speech rate — otherwise a 12-"word" Chinese
clip would run three times too long.

Global variables:
    SCRIPT_PATTERNS: language -> regex matching characters of its writing system.
    CHARS_PER_WORD: language -> characters that take as long to speak as one word.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

from axory.logging_setup import get_logger

log = get_logger("axory.transcripts.segment")

# One regex per writing system; languages sharing a script share a pattern.
_LATIN = r"A-Za-zÀ-ɏ"
_ARABIC = r"؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿"
_DEVANAGARI = r"ऀ-ॿ"

SCRIPT_PATTERNS: dict[str, re.Pattern[str]] = {
    lang: re.compile(f"[{_LATIN}]")
    for lang in (
        "en", "es", "fr", "pt", "de", "it", "nl", "pl", "cs", "hu", "sv", "da",
        "no", "fi", "ro", "tr", "vi", "id", "sw",
    )
}
SCRIPT_PATTERNS.update({
    "hi": re.compile(f"[{_DEVANAGARI}]"),
    "mr": re.compile(f"[{_DEVANAGARI}]"),
    "ar": re.compile(f"[{_ARABIC}]"),
    "ur": re.compile(f"[{_ARABIC}]"),
    "fa": re.compile(f"[{_ARABIC}]"),
    "bn": re.compile(r"[ঀ-৿]"),
    "gu": re.compile(r"[઀-૿]"),
    "pa": re.compile(r"[਀-੿]"),
    "ta": re.compile(r"[஀-௿]"),
    "te": re.compile(r"[ఀ-౿]"),
    "kn": re.compile(r"[ಀ-೿]"),
    "ml": re.compile(r"[ഀ-ൿ]"),
    "th": re.compile(r"[฀-๿]"),
    "my": re.compile(r"[က-႟]"),
    "el": re.compile(r"[Ͱ-Ͽἀ-῿]"),
    "he": re.compile(r"[֐-׿]"),
    "ru": re.compile(r"[Ѐ-ӿ]"),
    "uk": re.compile(r"[Ѐ-ӿ]"),
    "zh": re.compile(r"[一-鿿㐀-䶿]"),
    "ja": re.compile(r"[぀-ヿ一-鿿]"),
    "ko": re.compile(r"[가-힯ᄀ-ᇿ]"),
})

# Fraction of letters that must belong to the language's own script.
# Latin-script languages get a lower bar: they legitimately contain names,
# loanwords and numerals from other Latin languages, and there is no way to tell
# Swedish from Danish by codepoint anyway.
_SCRIPT_THRESHOLD_NATIVE = 0.60
_SCRIPT_THRESHOLD_LATIN = 0.85
_LATIN_SCRIPT_LANGUAGES = frozenset(
    lang for lang, pattern in SCRIPT_PATTERNS.items() if pattern.pattern == f"[{_LATIN}]"
)

# Spoken length of one character relative to one English word, so that clip
# duration stays near 5 s regardless of writing system.
CHARS_PER_WORD: dict[str, float] = {"zh": 2.0, "ja": 3.0, "th": 3.5, "my": 3.5}

# Sentence terminators across all 40 languages, including the ideographic and
# Indic ones that a naive `[.!?]` split would miss entirely.
_TERMINATORS = ".!?।॥۔؟。！？၊။߹;;"
_SENTENCE_SPLIT = re.compile(f"(?<=[{re.escape(_TERMINATORS)}])\\s*")

_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKUP = re.compile(r"\[\[[^\]]*\]\]|\{\{[^}]*\}\}|</?[a-zA-Z][^>]*>|&[a-z]+;|\[\d+\]")
_BRACKETED = re.compile(r"[\[\]<>{}|]")
_WHITESPACE = re.compile(r"\s+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
# A line that is mostly punctuation or digits reads as noise when spoken.
_MOSTLY_SYMBOLS = re.compile(r"^[\W\d_]+$")

MIN_WORDS = 3


@dataclass(frozen=True)
class Utterance:
    """One ready-to-speak line and its measured length in word-equivalents."""

    text: str
    words: float


def count_words(text: str, language: str) -> float:
    """Length in word-equivalents, i.e. units that take ~0.4 s to speak."""
    ratio = CHARS_PER_WORD.get(language)
    if ratio:
        # Count only substantive characters; spaces and punctuation are free.
        chars = sum(1 for ch in text if not ch.isspace() and not _is_punct(ch))
        return chars / ratio
    return float(len(text.split()))


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def clean_text(raw: str) -> str:
    """Strip the markup, URLs and citation residue that survive corpus export."""
    text = unicodedata.normalize("NFC", raw)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _MARKUP.sub(" ", text)
    text = _BRACKETED.sub(" ", text)
    # Control characters other than newline confuse both tokenisers and TTS
    # front-ends; a soft hyphen in particular gets read aloud by some models.
    text = "".join(
        ch for ch in text
        if ch == "\n" or not unicodedata.category(ch).startswith("C")
    )
    return _WHITESPACE.sub(" ", text).strip()


def script_ok(text: str, language: str) -> bool:
    """True when the text is really written in `language`'s script."""
    pattern = SCRIPT_PATTERNS.get(language)
    if pattern is None:
        return True
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    matched = sum(1 for ch in letters if pattern.match(ch))
    threshold = (
        _SCRIPT_THRESHOLD_LATIN if language in _LATIN_SCRIPT_LANGUAGES
        else _SCRIPT_THRESHOLD_NATIVE
    )
    return matched / len(letters) >= threshold


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text)]
    return [p for p in parts if p]


def _acceptable(sentence: str, language: str) -> bool:
    if len(sentence) < 4 or _MOSTLY_SYMBOLS.match(sentence):
        return False
    # Wikipedia section headers and table rows arrive as short all-caps or
    # bullet fragments; they are not sentences and read badly aloud.
    if sentence.startswith(("*", "#", "=", "-", "|")):
        return False
    return script_ok(sentence, language)


def _pack(
    pieces: Iterable[str],
    language: str,
    target_words: float,
    max_words: float,
    oversize: "Callable[[str], Iterator[Utterance]]",
) -> Iterator[Utterance]:
    """Greedily combine pieces into chunks of roughly `target_words`.

    A chunk is only closed once it is at least `min_fill` long, so a run of very
    short sentences merges into one natural clip instead of a stream of
    one-second stubs. It is closed early — regardless of fill — when the next
    piece would push it past the hard `max_words` ceiling, which is what keeps
    every clip under the operator's 11-second limit.

    `oversize` handles a single piece that is itself longer than the ceiling.
    """
    min_fill = max(float(MIN_WORDS), target_words * 0.55)
    buffer: list[str] = []
    buffered = 0.0

    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        words = count_words(piece, language)
        if words > max_words:
            if buffered >= MIN_WORDS:
                yield Utterance(" ".join(buffer), buffered)
            buffer, buffered = [], 0.0
            yield from oversize(piece)
            continue
        combined = buffered + words
        if buffered and (combined > max_words or (combined > target_words and buffered >= min_fill)):
            yield Utterance(" ".join(buffer), buffered)
            buffer, buffered = [], 0.0
        buffer.append(piece)
        buffered += words

    if buffered >= MIN_WORDS:
        yield Utterance(" ".join(buffer), buffered)


def segment(
    document: str,
    language: str,
    *,
    target_words: float,
    max_words: float,
) -> Iterator[Utterance]:
    """Yield packed utterances from one raw document.

    Sentences that fail the script check are dropped, and the chunk in progress
    is flushed at that point rather than joined across the gap — splicing text
    from either side of a discarded span would produce an incoherent utterance.
    """
    cleaned = clean_text(document)
    if not cleaned:
        return

    def run(sentences: list[str]) -> Iterator[Utterance]:
        return _pack(
            sentences, language, target_words, max_words,
            lambda piece: _split_long(piece, language, target_words, max_words),
        )

    group: list[str] = []
    for sentence in split_sentences(cleaned):
        if _acceptable(sentence, language):
            group.append(sentence)
            continue
        if group:
            yield from run(group)
            group = []
    if group:
        yield from run(group)


_CLAUSE_SPLIT = re.compile(r"(?<=[,;:،؛、，॥])\s*")


def _split_long(
    sentence: str, language: str, target_words: float, max_words: float
) -> Iterator[Utterance]:
    """Break one over-long sentence at clause boundaries, then by brute force."""
    chunks = [c for c in _CLAUSE_SPLIT.split(sentence) if c.strip()] or [sentence]
    yield from _pack(
        chunks, language, target_words, max_words,
        lambda piece: _hard_wrap(piece, language, target_words, max_words),
    )


def _hard_wrap(
    text: str, language: str, target_words: float, max_words: float
) -> Iterator[Utterance]:
    """Last resort: cut a punctuation-free run into target-sized pieces."""
    ratio = CHARS_PER_WORD.get(language)
    if ratio:
        size = max(1, int(target_words * ratio))
        for start in range(0, len(text), size):
            piece = text[start:start + size].strip()
            words = count_words(piece, language)
            if words >= MIN_WORDS:
                yield Utterance(piece, words)
        return
    tokens = text.split()
    size = max(MIN_WORDS, int(target_words))
    for start in range(0, len(tokens), size):
        piece = " ".join(tokens[start:start + size])
        words = float(len(tokens[start:start + size]))
        if words >= MIN_WORDS:
            yield Utterance(piece, words)


def segment_stream(
    documents: Iterable[str],
    language: str,
    *,
    target_words: float,
    max_words: float,
) -> Iterator[Utterance]:
    for document in documents:
        try:
            yield from segment(
                document, language, target_words=target_words, max_words=max_words
            )
        except Exception as exc:  # one malformed record must not end the stream
            log.warning("segmentation failed for a %s record: %s", language, exc)
