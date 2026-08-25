"""Matcha-TTS — the LiteRT export of the LJSpeech checkpoint, orchestrated on the host.

Conditional flow matching over an 80-bin mel, decoded by HiFi-GAN T2 v1. No FFT
anywhere in the synthesis path. 22.05 kHz, one LJSpeech voice, English only.
`shivammehta25/Matcha-TTS` on the Hub is a 404, so this row is the
`litert-community` conversion: four fp16 `.tflite` graphs totalling 92 MB, an
`emb.bin` phoneme table, a 275k-entry espeak dictionary, and a `config.json`
carrying every constant the pipeline needs. Converted graph-by-graph against
torch at corr 1.000000, end-to-end waveform corr >= 0.99, per the model card.

CPU ONLY, AND THAT IS THE POINT. LiteRT's Linux wheel is XNNPACK on CPU; there
is no CUDA delegate to want. At four threads one worker runs about 5.7x real
time, so this row's 5.9 h is roughly an hour of one core-group, and a dozen
workers finish it in minutes. It is the cheapest model in the catalog and the
one to open the parallelism ladder with. `device` is accepted and ignored.

THE HOST DOES THE WORK BETWEEN THE GRAPHS, and the model card spells out
exactly what: text -> G2P -> embedding lookup and blank interspersal -> text
encoder -> durations and length regulation -> an Euler ODE loop over the
decoder -> denormalise -> vocoder. Every constant below is read from
`config.json` rather than typed in, except the ones the card states in prose
(`ceil(exp(logw)) * length_scale`, `mel = x * std + mean`) which are asserted by
the shapes. The duration path is the `generate_path` of upstream Matcha
rewritten as one `searchsorted`: frame t takes `mu_x[i]` for the smallest i whose
cumulative duration exceeds t, which is what the cumsum-and-difference in torch
computes.

G2P IS A DICTIONARY WITH A NEURAL FALLBACK, because the export replaced espeak
with `dp_g2p_matcha_fp16.tflite`, a DeepPhonemizer forward transformer. Its
decoding is CTC-shaped and easy to get wrong: each character is fed three times
(`char_repeats`), and the output is read by dropping the blanks *first* and then
collapsing runs -- `unique_consecutive` after the zeros are gone, upstream's
`get_dedup_tokens`. Decoded any other way "matcha" comes out "mmmaetʃʃə".
Checked against the dictionary on words that appear in both: committee, world,
reconvened and photosynthesis all round-trip identically.

NUMBERS AND ABBREVIATIONS ARE EXPANDED HERE, which upstream does not have to do.
VITS-lineage `english_cleaners2` only unidecodes, lowercases and expands
abbreviations, because espeak reads "1997" and "Dr." by itself. A lookup table
cannot: every digit would simply be dropped, since no digit is in the 178-symbol
set. So the inflect-based number expansion from Matcha's own `text/numbers.py`
is reproduced, including the year rule that reads 1997 as "nineteen ninety-seven"
rather than "one thousand nine hundred ninety-seven".

LONG TEXT IS SPLIT, because the graphs are fixed-shape: 256 interspersed symbols
in and 512 mel frames out, which is 5.94 s. Padding makes shorter inputs a
no-op, but nothing makes a longer one fit. Text is therefore broken at sentence
boundaries, then at clause punctuation, then between words, into chunks whose
predicted frame count fits; the text encoder is cheap, so the fit is measured
rather than guessed, and a chunk that still overruns is halved and retried. The
pieces are joined with a short pause. This corpus averages 5 s a clip, so most
calls are one chunk and the seam never appears.
"""
PIP_PACKAGES = [
    # Google's LiteRT runtime; the `tflite-runtime` name is the retired one.
    "ai-edge-litert>=1.2.0",
    "numpy",
    "soundfile",
    "huggingface_hub>=0.34.0",
    # Both are upstream Matcha dependencies, used here for the cleaner only.
    "inflect",
    "Unidecode",
    # Deliberately absent: torch. Nothing in this pipeline needs it, and a
    # torch-free venv is 200 MB instead of 5 GB.
]

ISOLATED_ENV = True

PYTHON_VERSION = "3.12"

SOURCE_CLONES = []


import gzip
import hashlib
import json
import math
import os
import re

_DEFAULT_REPO = "litert-community/Matcha-TTS"

_TEXT_ENCODER = "matcha_textenc_fp16.tflite"
_DECODER = "matcha_decoder_fp16.tflite"
_VOCODER = "matcha_vocoder_fp16.tflite"
_G2P = "dp_g2p_matcha_fp16.tflite"

_SUPPORTED = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# XNNPACK threads per interpreter. Four is where this graph stops scaling on
# this host; the parallelism worth having is more workers, not wider ones.
_THREADS = int(os.environ.get("AXORY_MATCHA_THREADS", "4") or 4)

# Upstream's sampling temperature for the initial noise, and its Euler step
# count. `config.json` carries the step count as `n_timesteps_default`.
_TEMPERATURE = 0.667

# Phonemes per chunk before the text encoder is consulted. The 512-frame ceiling
# works out near 93 phonemes at the LJSpeech speaking rate, so this leaves room
# for a slow chunk rather than paying for a re-split on most of them.
_CHUNK_PHONEMES = 88

# Silence between concatenated chunks, in seconds.
_JOIN_PAUSE = 0.10


class _Runtime:
    def __init__(self, models, config, meta, symbols, emb, lexicon, rate):
        self.models = models
        self.config = config
        self.meta = meta
        self.symbols = symbols
        self.emb = emb
        self.lexicon = lexicon
        self.rate = rate
        # word -> phoneme string, for the neural fallback only
        self.guessed: dict = {}


# ---------------------------------------------------------------- text cleaning

_ABBREVIATIONS = [
    (re.compile(rf"\b{first}\.", re.IGNORECASE), second)
    for first, second in [
        ("mrs", "misess"), ("mr", "mister"), ("dr", "doctor"), ("st", "saint"),
        ("co", "company"), ("jr", "junior"), ("maj", "major"), ("gen", "general"),
        ("drs", "doctors"), ("rev", "reverend"), ("lt", "lieutenant"),
        ("hon", "honorable"), ("sgt", "sergeant"), ("capt", "captain"),
        ("esq", "esquire"), ("ltd", "limited"), ("col", "colonel"), ("ft", "fort"),
    ]
]

_COMMA_NUMBER = re.compile(r"([0-9][0-9\,]+[0-9])")
_DECIMAL_NUMBER = re.compile(r"([0-9]+\.[0-9]+)")
_POUNDS = re.compile(r"£([0-9\,]*[0-9]+)")
_DOLLARS = re.compile(r"\$([0-9\.\,]*[0-9]+)")
_ORDINAL = re.compile(r"[0-9]+(st|nd|rd|th)")
_NUMBER = re.compile(r"[0-9]+")
_WHITESPACE = re.compile(r"\s+")

_inflect = None


def _engine():
    global _inflect
    if _inflect is None:
        import inflect

        _inflect = inflect.engine()
    return _inflect


def _expand_dollars(match) -> str:
    parts = match.group(1).replace(",", "").split(".")
    if len(parts) > 2:
        return match.group(1) + " dollars"
    dollars = int(parts[0]) if parts[0] else 0
    cents = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    if dollars and cents:
        return (f"{dollars} {'dollar' if dollars == 1 else 'dollars'}, "
                f"{cents} {'cent' if cents == 1 else 'cents'}")
    if dollars:
        return f"{dollars} {'dollar' if dollars == 1 else 'dollars'}"
    if cents:
        return f"{cents} {'cent' if cents == 1 else 'cents'}"
    return "zero dollars"


def _expand_number(match) -> str:
    number = int(match.group(0))
    # Upstream's year rule: 1997 is "nineteen ninety-seven", not "one thousand
    # nine hundred and ninety-seven".
    if 1000 < number < 3000:
        if number == 2000:
            return "two thousand"
        if 2000 < number < 2010:
            return "two thousand " + _engine().number_to_words(number % 100)
        if number % 100 == 0:
            return _engine().number_to_words(number // 100) + " hundred"
        return _engine().number_to_words(number, andword="", zero="oh",
                                         group=2).replace(", ", " ")
    return _engine().number_to_words(number, andword="")


def _clean(text: str) -> str:
    """VITS-lineage `english_cleaners2`, plus the numbers espeak used to read."""
    from unidecode import unidecode

    text = unidecode(text)
    text = text.lower()
    for pattern, replacement in _ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    text = _COMMA_NUMBER.sub(lambda m: m.group(1).replace(",", ""), text)
    text = _POUNDS.sub(lambda m: m.group(1) + " pounds", text)
    text = _DOLLARS.sub(_expand_dollars, text)
    text = _DECIMAL_NUMBER.sub(lambda m: m.group(1).replace(".", " point "), text)
    text = _ORDINAL.sub(lambda m: _engine().number_to_words(m.group(0)), text)
    text = _NUMBER.sub(_expand_number, text)
    # Last, because inflect writes "twenty-first". The hyphen is not one of the
    # 178 symbols, so left alone it would be dropped and the two halves would
    # run together into a word the dictionary has never seen; espeak treated it
    # as a break, and so does this. `unidecode` has already turned an em dash
    # into "--", which lands here as the same break.
    text = re.sub(r"-+", " ", text)
    return _WHITESPACE.sub(" ", text).strip()


# ---------------------------------------------------------------------- runtime

def _interpreter(path: str):
    from ai_edge_litert.interpreter import Interpreter

    handle = Interpreter(model_path=path, num_threads=_THREADS)
    handle.allocate_tensors()
    return handle


def _run(handle, arrays):
    import numpy as np

    for detail, array in zip(handle.get_input_details(), arrays):
        handle.set_tensor(detail["index"], np.ascontiguousarray(array, dtype=np.float32))
    handle.invoke()
    return [handle.get_tensor(detail["index"]) for detail in handle.get_output_details()]


def load(hf_model_id: str, device: str):
    import numpy as np
    from huggingface_hub import snapshot_download

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    root = snapshot_download(
        repo, allow_patterns=["*.tflite", "*.bin", "*.json", "*.gz"],
    )

    config = json.load(open(os.path.join(root, "config.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(root, "g2p_meta.json"), encoding="utf-8"))
    symbols = {symbol: index for index, symbol in enumerate(config["symbols"])}
    emb = np.fromfile(os.path.join(root, "emb.bin"), dtype=np.float32).reshape(
        config["n_vocab"], config["n_channels"]
    )

    lexicon = {}
    with gzip.open(os.path.join(root, "g2p_dict.txt.gz"), "rt", encoding="utf-8") as handle:
        for line in handle:
            word, _, phonemes = line.rstrip("\n").partition("\t")
            if word and phonemes:
                lexicon[word] = phonemes

    models = {
        name: _interpreter(os.path.join(root, name))
        for name in (_G2P, _TEXT_ENCODER, _DECODER, _VOCODER)
    }
    return _Runtime(models, config, meta, symbols, emb, lexicon,
                    int(config["sample_rate"]))


# -------------------------------------------------------------------------- g2p

def _guess(runtime, word: str) -> str:
    """DeepPhonemizer forward pass for a word the dictionary does not have."""
    import numpy as np

    hit = runtime.guessed.get(word)
    if hit is not None:
        return hit

    meta = runtime.meta
    char2idx = meta["char2idx"]
    repeats = int(meta["char_repeats"])
    limit = int(meta["MAXT"])
    special = {0, int(meta["start"]), int(meta["end"])}

    sequence = [int(meta["start"])]
    for character in word:
        index = char2idx.get(character)
        if index is None:
            continue
        sequence.extend([int(index)] * repeats)
    sequence.append(int(meta["end"]))
    # A word long enough to overflow 96 slots is not a word; the tail is dropped
    # rather than the clip, and the dictionary covers everything real anyway.
    sequence = sequence[:limit]

    buffer = np.zeros((1, limit), np.float32)
    buffer[0, : len(sequence)] = sequence
    logits = _run(runtime.models[_G2P], [buffer])[0]

    # Blanks out first, then collapse runs -- upstream's `get_dedup_tokens`. The
    # other order merges phonemes that a blank was keeping apart.
    ids = [int(value) for value in logits[0].argmax(-1)[: len(sequence)] if int(value) != 0]
    deduped = [value for position, value in enumerate(ids)
               if position == 0 or value != ids[position - 1]]
    idx2ph = meta["idx2ph"]
    guess = "".join(idx2ph.get(str(value), "") for value in deduped if value not in special)

    if len(runtime.guessed) > 20000:
        runtime.guessed.clear()
    runtime.guessed[word] = guess
    return guess


def _phonemise(runtime, text: str) -> str:
    pieces = []
    for token in re.findall(r"[a-z']+|[^a-z']", _clean(text)):
        if token[:1].isalpha():
            pieces.append(runtime.lexicon.get(token) or _guess(runtime, token))
        else:
            pieces.append(token)
    return _WHITESPACE.sub(" ", "".join(pieces)).strip()


def _to_ids(runtime, phonemes: str) -> list:
    return [runtime.symbols[character] for character in phonemes
            if character in runtime.symbols]


def _intersperse(sequence: list) -> list:
    """A blank between, before and after every symbol, as upstream does."""
    result = [0] * (len(sequence) * 2 + 1)
    result[1::2] = sequence
    return result


# ------------------------------------------------------------------- synthesis

def _sinusoidal(t: float, dim: int):
    """`SinusoidalPosEmb(dim)(t)` with upstream's scale of 1000."""
    import numpy as np

    half = dim // 2
    step = math.log(10000.0) / (half - 1)
    frequencies = np.exp(np.arange(half, dtype=np.float64) * -step)
    arguments = 1000.0 * float(t) * frequencies
    return np.concatenate([np.sin(arguments), np.cos(arguments)]).astype(np.float32)[None, :]


def _durations(runtime, ids: list):
    """Text encoder plus the length regulator; returns mu_y, frame count."""
    import numpy as np

    config = runtime.config
    max_text = int(config["MAX_TEXT"])
    count = len(ids)
    if count > max_text:
        return None, max_text * 99

    embedded = np.zeros((1, max_text, int(config["n_channels"])), np.float32)
    embedded[0, :count] = runtime.emb[np.asarray(ids, dtype=np.int64)]
    text_mask = np.zeros((1, 1, max_text), np.float32)
    text_mask[0, 0, :count] = 1.0

    mu_x, logw = _run(runtime.models[_TEXT_ENCODER], [embedded, text_mask])
    widths = np.ceil(np.exp(logw[0, 0, :count])) * float(config["length_scale"])
    cumulative = np.cumsum(widths)
    frames = int(cumulative[-1])
    if frames < 1 or frames > int(config["MAX_MEL"]):
        return None, frames

    index = np.searchsorted(cumulative, np.arange(frames), side="right")
    mu_y = np.zeros((1, int(config["n_feats"]), int(config["MAX_MEL"])), np.float32)
    mu_y[0, :, :frames] = mu_x[0][:, index]
    return mu_y, frames


def _render(runtime, mu_y, frames: int, seed: int):
    import numpy as np

    config = runtime.config
    max_mel = int(config["MAX_MEL"])
    mask = np.zeros((1, 1, max_mel), np.float32)
    mask[0, 0, :frames] = 1.0

    generator = np.random.default_rng(seed)
    x = (generator.standard_normal((1, int(config["n_feats"]), max_mel))
         * _TEMPERATURE).astype(np.float32) * mask

    steps = int(config["n_timesteps_default"])
    span = np.linspace(0.0, 1.0, steps + 1)
    t, delta = span[0], span[1] - span[0]
    time_embed = _sinusoidal
    for step in range(1, len(span)):
        velocity = _run(runtime.models[_DECODER],
                        [x, mu_y, time_embed(t, int(config["in_channels"])), mask])[0]
        x = x + delta * velocity
        t = t + delta
        if step < len(span) - 1:
            delta = span[step + 1] - t

    mel = (x * float(config["mel_std"]) + float(config["mel_mean"])) * mask
    wave = _run(runtime.models[_VOCODER], [mel])[0][0, 0]
    return wave[: frames * int(config["hop"])].astype(np.float32)


def _split(runtime, text: str) -> list:
    """Chunks whose phoneme count fits, split at the weakest boundary available."""
    sentences = [piece.strip() for piece in re.split(r"(?<=[.!?…])\s+", text) if piece.strip()]
    chunks, current, budget = [], [], 0
    for sentence in sentences:
        cost = len(_phonemise(runtime, sentence))
        if current and budget + cost > _CHUNK_PHONEMES:
            chunks.append(" ".join(current))
            current, budget = [], 0
        if cost > _CHUNK_PHONEMES:
            if current:
                chunks.append(" ".join(current))
                current, budget = [], 0
            chunks.extend(_split_clause(runtime, sentence))
            continue
        current.append(sentence)
        budget += cost
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


def _split_clause(runtime, sentence: str) -> list:
    """A sentence too long for one graph, broken at commas and then at spaces."""
    parts = [piece.strip() for piece in re.split(r"(?<=[,;:—])\s+", sentence) if piece.strip()]
    chunks, current, budget = [], [], 0
    for part in parts:
        cost = len(_phonemise(runtime, part))
        if current and budget + cost > _CHUNK_PHONEMES:
            chunks.append(" ".join(current))
            current, budget = [], 0
        if cost > _CHUNK_PHONEMES:
            if current:
                chunks.append(" ".join(current))
                current, budget = [], 0
            words = part.split()
            half = max(1, len(words) // 2)
            chunks.extend(_split_clause(runtime, " ".join(words[:half])) if half > 1
                          else [" ".join(words[:half])])
            chunks.extend(_split_clause(runtime, " ".join(words[half:])) if len(words) - half > 1
                          else [" ".join(words[half:])])
            continue
        current.append(part)
        budget += cost
    if current:
        chunks.append(" ".join(current))
    return chunks or [sentence]


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    code = (language or "").strip().lower()
    if code not in _UNSPECIFIED and code not in _SUPPORTED:
        raise RuntimeError(
            f"Matcha-TTS here is the LJSpeech English checkpoint; asked for {language!r}"
        )

    body = (text or "").strip()
    if not body:
        raise RuntimeError("Matcha-TTS was handed empty text")

    base = int.from_bytes(hashlib.sha1(body.encode("utf-8")).digest()[:4], "big")

    pieces = []
    for position, chunk in enumerate(_split(runtime, body)):
        ids = _intersperse(_to_ids(runtime, _phonemise(runtime, chunk)))
        if len(ids) < 3:
            continue
        mu_y, frames = _durations(runtime, ids)
        if mu_y is None:
            # The measured length overran what the splitter predicted. Halve at a
            # word boundary and take both halves rather than truncate the script.
            words = chunk.split()
            if len(words) < 2:
                raise RuntimeError(
                    f"a single word needs {frames} mel frames, over the graph's "
                    f"{runtime.config['MAX_MEL']}"
                )
            half = len(words) // 2
            for offset, part in enumerate((" ".join(words[:half]), " ".join(words[half:]))):
                sub_ids = _intersperse(_to_ids(runtime, _phonemise(runtime, part)))
                sub_mu, sub_frames = _durations(runtime, sub_ids)
                if sub_mu is None:
                    raise RuntimeError(f"chunk still overruns after splitting: {part!r}")
                pieces.append(_render(runtime, sub_mu, sub_frames,
                                      base + position * 17 + offset))
            continue
        pieces.append(_render(runtime, mu_y, frames, base + position * 17))

    if not pieces:
        raise RuntimeError(f"Matcha-TTS found no pronounceable symbols in {body[:60]!r}")

    if len(pieces) == 1:
        wave = pieces[0]
    else:
        gap = np.zeros(int(_JOIN_PAUSE * runtime.rate), np.float32)
        joined = []
        for position, piece in enumerate(pieces):
            if position:
                joined.append(gap)
            joined.append(piece)
        wave = np.concatenate(joined)

    if wave.size < runtime.rate // 20:
        raise RuntimeError(
            f"Matcha-TTS returned {wave.size} samples for {len(body)} characters"
        )
    sf.write(out_wav, np.ascontiguousarray(wave, dtype=np.float32), runtime.rate)
    return runtime.rate
