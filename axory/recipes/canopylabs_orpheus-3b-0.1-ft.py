"""Orpheus 3B — hand-written recipe.

`config.json` says `LlamaForCausalLM`, so every Auto* class loads this happily
and hands back a text model. That is the trap: the checkpoint really is a Llama,
but the tokens it emits are SNAC audio codes, not words. `AutoModelForCausalLM`
plus `tokenizer.decode` produces a string of `<custom_token_...>` and no audio,
which is why nothing auto-wired even once the gate was lifted — there is no
"does not recognize this architecture" error to catch, just a text model that
answers the wrong question.

NOT THE `orpheus-speech` PACKAGE. PyPI has one (0.1.0, `install_requires=["snac",
"vllm"]`), and it is a streaming wrapper: `AsyncLLMEngine` feeding a background
thread that yields 2048-sample chunks through a `queue.Queue`, decoded with a
28-token sliding window. That shape is built for a socket, not for a dataset —
it re-decodes overlapping windows, drops the head and tail of the utterance, and
pulls an unpinned `vllm` into the environment. This recipe reimplements the same
protocol against `transformers`, which also makes it batchable.

THE PROTOCOL, read off `orpheus_tts/engine_class.py` and `decoder.py`:

  prompt ids = [128259] + tokenizer(f"{voice}: {text}") + [128009, 128260,
                                                           128261, 128257]

  `<custom_token_N>` is vocabulary id `128256 + N` (checked against the
  tokenizer, not assumed), and upstream's
  `int(N) - 10 - ((index % 7) * 4096)` therefore becomes

      code = token_id - 128266 - ((index % 7) * 4096)

  over the running index of *audio* tokens. Seven codes make one frame and fan
  out into SNAC's three levels as 1 / 2 / 4: positions 0 | 1,4 | 2,3,5,6.

DECODED ONCE, NOT IN A SLIDING WINDOW. Upstream decodes `buffer[-28:]` every
seventh token and keeps `audio_hat[:, :, 2048:4096]` of each result, because a
streaming client needs audio before generation finishes. Offline we have the
whole code sequence, so the levels are assembled once and `snac.decode` runs
once over the lot. That is both faster and more correct — the windowed version
never emits the first 27 tokens' audio at all.

DESYNC IS AN ERROR HERE. A token whose id lands outside the 4096-wide window its
position calls for means the model has slipped a frame, and every code after it
decodes at the wrong level. Upstream silently drops such frames; this raises, so
the clip is rejected with a reason instead of being written as noise.

SEVEN LANGUAGES, SEVEN CHECKPOINTS. `canopylabs/orpheus-3b-0.1-ft` is the
English finetune and its card is `language: - en`; the other six languages live
in the `orpheus-multilingual-research-release` collection as separate
`3b-<lang>-ft-research_release` repos, each with its own voice names. Asking the
English checkpoint for Spanish yields English phonemes under a Spanish label, so
this recipe routes each request to the checkpoint that was trained for it and
raises for a language no checkpoint covers.

  en -> canopylabs/orpheus-3b-0.1-ft          (the id the catalog passes in)
  de -> canopylabs/3b-de-ft-research_release
  fr -> canopylabs/3b-fr-ft-research_release
  es -> canopylabs/3b-es_it-ft-research_release
  it -> canopylabs/3b-es_it-ft-research_release   (one checkpoint, two languages)
  zh -> canopylabs/3b-zh-ft-research_release
  ko -> canopylabs/3b-ko-ft-research_release
  hi -> canopylabs/3b-hi-ft-research_release

ONE CHECKPOINT RESIDENT AT A TIME. Seven 3B models in bf16 is ~46 GB per worker,
which would cost the instance ladder most of its rungs for no benefit: the
planner emits slices grouped by language, so a worker sees all of `en`, then all
of `zh`, and so on. The cache therefore holds exactly one model and swaps when
the language moves to a different repo — six swaps over the whole run, and none
at all within a language. Tokenizers are kept for every language, being small.
The cache is keyed by *repo* rather than language so the Spanish/Italian
boundary costs nothing.

A batch may still straddle a boundary, since the pool fills batches from a
stream that does not know where the language changes. `_run` groups the batch by
checkpoint and generates each group separately, so a straddling batch costs one
extra swap rather than producing Italian in a Spanish voice.

VOICE NAMES ARE PER LANGUAGE, and they are the whole conditioning signal: the
prompt is `f"{name}: {text}"` and the finetunes were trained on their own name
sets. Only the English names are confirmed; see the note on `_VOICES`.

REPETITION PENALTY IS NOT OPTIONAL. Upstream: "`repetition_penalty>=1.1` is
required for stable generations." Without it the model loops a frame until the
token budget runs out. 1.1 is the floor rather than the package's 1.3 because
the same sentence notes that raising it makes the model speak faster, and this
row is measured on duration.
"""
# `snac` is the SNAC codec (`hubertsiuzdak/snac_24khz`, ~20 MB). Everything else
# is already in the shared venv, and a plain Llama needs no pinning, so this
# recipe stays out of an isolated environment.
PIP_PACKAGES = [
    "snac",
    "torch",
    "transformers",
    "soundfile",
    "numpy",
]

import hashlib

# `<custom_token_N>` -> id `128256 + N`; audio codes start at N = 10.
_AUDIO_BASE = 128266
_CODEBOOK = 4096
_FRAME = 7

# Verified against the tokenizer at load: 3 opens the human turn, 9 closes it,
# 4/5 close the header, 1 opens audio and 2 ends it.
_PROMPT_PREFIX = (128259,)
_PROMPT_SUFFIX = (128009, 128260, 128261, 128257)
_AUDIO_EOS = 128258
# An unused custom token. Only ever sits behind a zeroed attention mask, so its
# value is irrelevant beyond not colliding with a real one.
_PAD_ID = 128263

# The checkpoint that speaks each language. `en` is a sentinel rather than a
# literal: the catalog owns the English repo id and passes it to `load`, so
# hard-coding it here would let the two disagree silently.
_EN = ""
_CHECKPOINTS = {
    "en": _EN,
    "de": "canopylabs/3b-de-ft-research_release",
    "fr": "canopylabs/3b-fr-ft-research_release",
    "es": "canopylabs/3b-es_it-ft-research_release",
    "it": "canopylabs/3b-es_it-ft-research_release",
    "zh": "canopylabs/3b-zh-ft-research_release",
    "ko": "canopylabs/3b-ko-ft-research_release",
    "hi": "canopylabs/3b-hi-ft-research_release",
}

# The English list is upstream's own, in its stated order of conversational
# realism, and is exercised by the smoke run. The other six are NOT VERIFIED:
# Canopy documents them nowhere it still serves — the README points at a blog
# page that is now a client-rendered shell, and the model cards say nothing — so
# they are transcribed from third-party documentation and the checkpoints that
# would settle the question are gated. An unknown prefix does not raise; it just
# produces an arbitrary speaker, so a wrong name here degrades quietly.
#
# Intelligibility does not test a name. Three English clips per name were
# transcribed with Whisper and scored as CER against the input text, including
# an invented control (`qxzvbn`): every real voice scored 0.00-0.02 and so did
# the control, because the finetune reads the line cleanly whatever prefix it is
# given. Checking a name means checking *speaker identity* — clips sharing a
# name must cluster under a speaker embedding, and a bogus name must not — so
# run that, not CER, once the multilingual repos open.
_VOICES = {
    "en": ("tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"),
    "de": ("jana", "thomas", "max"),
    "fr": ("pierre", "amelie", "marie"),
    "es": ("javi", "sergio", "maria"),
    "it": ("pietro", "giulia", "carlo"),
    "zh": ("长乐", "白芷"),
    "ko": ("유나", "준서"),
    "hi": ("ऋतिका",),
}

_TEMPERATURE = 0.6
_TOP_P = 0.8
_REPETITION_PENALTY = 1.1
# ~82 audio tokens per second of speech, so this is ~14 s — comfortably past the
# 11 s ceiling the planner enforces, which leaves the duration gate rather than
# the token budget deciding what is too long. A mid-word truncation would be
# rejected anyway, and rejected clips still cost their generation time.
_MAX_NEW_TOKENS = 1200

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}


class _Runtime:
    """One SNAC decoder, every tokenizer, and exactly one language model.

    See the docstring: holding all seven checkpoints would cost ~46 GB per
    worker to save six loads over a 55-hour run.
    """

    def __init__(self, base_repo: str, snac, device, rate):
        self.base_repo = base_repo
        self.snac = snac
        self.device = device
        self.rate = rate
        self.repo = ""
        self.model = None
        self.tokenizer = None
        self._tokenizers = {}

    def repo_for(self, language: str) -> str:
        return _CHECKPOINTS[language] or self.base_repo

    def _tokenizer(self, repo: str):
        if repo not in self._tokenizers:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(repo)
            # Batched generation on a decoder-only model has to pad on the left,
            # or the pad run sits between the prompt and the first generated
            # token.
            tokenizer.padding_side = "left"
            _check_numbering(tokenizer, repo)
            self._tokenizers[repo] = tokenizer
        return self._tokenizers[repo]

    def select(self, language: str) -> None:
        """Make `self.model` the checkpoint for `language`, loading if needed."""
        import torch
        from transformers import AutoModelForCausalLM

        repo = self.repo_for(language)
        if repo == self.repo and self.model is not None:
            return

        if self.model is not None:
            print(f"  [orpheus] swapping {self.repo} -> {repo} for {language}")
            self.model = None
            self.repo = ""
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()

        model = AutoModelForCausalLM.from_pretrained(
            repo,
            dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
        ).to(self.device)
        model.eval()
        model.generation_config.pad_token_id = _PAD_ID
        self.model = model
        self.tokenizer = self._tokenizer(repo)
        self.repo = repo


def _check_numbering(tokenizer, repo: str) -> None:
    """`<custom_token_N>` must be id `128256 + N`.

    The control ids are quoted from upstream and every multilingual checkpoint
    is a finetune of the same base, so they should agree — but a checkpoint that
    numbered them differently would still tokenize every prompt and still return
    audio-shaped garbage, with nothing to catch. Checked per repo rather than
    once, because this recipe now loads seven of them.
    """
    for offset in (0, 1, 2, 3, 4, 5, 10):
        expected = 128256 + offset
        actual = tokenizer.convert_tokens_to_ids(f"<custom_token_{offset}>")
        if actual != expected:
            raise RuntimeError(
                f"unexpected Orpheus token numbering in {repo}: "
                f"<custom_token_{offset}> is {actual}, not {expected}"
            )


def _language(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists, and English is
        # the checkpoint `load` already has resident.
        return "en"
    code = requested.split("-")[0]
    if code not in _CHECKPOINTS:
        raise RuntimeError(
            f"no Orpheus checkpoint speaks {language!r}; the family covers "
            + ", ".join(sorted(_CHECKPOINTS))
        )
    return code


def _voice(text: str, language: str, voice_id: str = "default") -> str:
    """A stable speaker for this line, from this language's own voice set.

    `voice="preset"` means the generator hands every clip `voice_id="default"`,
    so the choice is the recipe's to make. Hashing the text spreads the dataset
    over every voice the language has and keeps a resumed run reproducing the
    same speaker for the same line.
    """
    voices = _VOICES[language]
    # A name the catalog rotates through `voice_id` wins when it is one of this
    # language's voices; anything else ("default", a reference path) falls back
    # to the hash, so the original behaviour is unchanged for every caller that
    # does not pass a preset name.
    if voice_id in voices:
        return voice_id
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return voices[digest[0] % len(voices)]


def load(hf_model_id: str, device: str):
    from snac import SNAC

    target = device if str(device).startswith("cuda") else "cpu"
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(target)
    runtime = _Runtime(hf_model_id, snac, target, 24000)
    # English eagerly, so the pool's load-time probe and its VRAM measurement
    # both see a fully populated worker rather than a lazy shell.
    runtime.select("en")
    return runtime


def _prompt_ids(runtime, text: str, voice: str) -> list:
    body = runtime.tokenizer(f"{voice}: {text}").input_ids
    return list(_PROMPT_PREFIX) + list(body) + list(_PROMPT_SUFFIX)


def _codes_from(generated) -> list:
    """SNAC codes for one clip, from its generated token ids."""
    codes = []
    for token in generated:
        token = int(token)
        if token == _AUDIO_EOS:
            break
        if token < _AUDIO_BASE:
            # Text-side tokens the model can still emit before it commits to
            # audio. They carry no code and must not advance the frame index.
            continue
        position = len(codes) % _FRAME
        code = token - _AUDIO_BASE - (position * _CODEBOOK)
        if not 0 <= code < _CODEBOOK:
            raise RuntimeError(
                f"Orpheus emitted token {token} at frame position {position}, "
                "which is outside that position's codebook — the frame stream "
                "has desynchronised and the rest would decode at the wrong "
                "SNAC level"
            )
        codes.append(code)
    # A partial final frame cannot be decoded; SNAC needs all three levels.
    return codes[: (len(codes) // _FRAME) * _FRAME]


def _decode(runtime, codes: list):
    import torch

    frames = len(codes) // _FRAME
    level0, level1, level2 = [], [], []
    for index in range(frames):
        base = index * _FRAME
        level0.append(codes[base])
        level1.extend((codes[base + 1], codes[base + 4]))
        level2.extend((codes[base + 2], codes[base + 3],
                       codes[base + 5], codes[base + 6]))

    hierarchy = [
        torch.tensor([level0], dtype=torch.int32, device=runtime.device),
        torch.tensor([level1], dtype=torch.int32, device=runtime.device),
        torch.tensor([level2], dtype=torch.int32, device=runtime.device),
    ]
    with torch.inference_mode():
        audio = runtime.snac.decode(hierarchy)
    return audio.squeeze().detach().float().cpu().numpy()


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    """Synthesise a batch, one checkpoint at a time.

    The pool fills a batch from a stream that does not know where the language
    changes, so a batch may straddle a boundary. Grouping by checkpoint keeps
    each generate call on the model that was trained for its text; the groups
    are visited in first-appearance order so the common case — a batch entirely
    within one language — does exactly one pass and no swap.
    """
    langs = [_language(language) for language in languages]

    groups: dict[str, list[int]] = {}
    for index, code in enumerate(langs):
        groups.setdefault(runtime.repo_for(code), []).append(index)

    rates: list = [None] * len(texts)
    wrote = False
    for indices in groups.values():
        runtime.select(langs[indices[0]])
        group = _generate(
            runtime,
            [texts[i] for i in indices],
            [out_wavs[i] for i in indices],
            [langs[i] for i in indices],
            [voice_ids[i] for i in indices],
        )
        for slot, rate in zip(indices, group):
            rates[slot] = rate
            wrote = wrote or rate is not None

    if not wrote:
        raise RuntimeError("Orpheus wrote no audio for any item in the batch")
    return rates


def _generate(runtime, texts, out_wavs, langs, voice_ids=None) -> list:
    """One `generate` call over items that share a checkpoint."""
    import soundfile as sf
    import torch

    voice_ids = list(voice_ids or ["default"] * len(texts))
    prompts = [
        _prompt_ids(runtime, text, _voice(text, lang, str(voice)))
        for text, lang, voice in zip(texts, langs, voice_ids)
    ]
    width = max(len(ids) for ids in prompts)
    input_ids, attention = [], []
    for ids in prompts:
        pad = width - len(ids)
        input_ids.append([_PAD_ID] * pad + ids)
        attention.append([0] * pad + [1] * len(ids))

    batch = torch.tensor(input_ids, dtype=torch.long, device=runtime.device)
    mask = torch.tensor(attention, dtype=torch.long, device=runtime.device)

    with torch.inference_mode():
        output = runtime.model.generate(
            input_ids=batch,
            attention_mask=mask,
            do_sample=True,
            temperature=_TEMPERATURE,
            top_p=_TOP_P,
            repetition_penalty=_REPETITION_PENALTY,
            max_new_tokens=_MAX_NEW_TOKENS,
            eos_token_id=_AUDIO_EOS,
            pad_token_id=_PAD_ID,
        )
    # Left padding means the prompt occupies the same width for every row, so
    # the continuation always starts at the same column.
    completions = output[:, batch.shape[1]:].tolist()

    rates = []
    for index, out_wav in enumerate(out_wavs):
        try:
            codes = _codes_from(completions[index])
            if not codes:
                raise RuntimeError("Orpheus produced no audio tokens for this text")
            samples = _decode(runtime, codes)
            if samples.size == 0:
                raise RuntimeError("SNAC decoded an empty waveform")
            sf.write(out_wav, samples, runtime.rate)
            rates.append(runtime.rate)
        except Exception:
            # One desynced or empty clip costs one clip. `synthesize` is `_run`
            # with a list of one, so the single-clip contract is unchanged.
            rates.append(None)
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [voice_id], [language])[0]
    if rate is None:
        raise RuntimeError("Orpheus produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(
        runtime, list(texts), list(out_wavs), list(voice_ids), list(languages),
    )


# One 3B Llama in bf16 (~6.5 GB) and a 20 MB codec resident at a time, whatever
# the language. The ladder can climb both axes; 16 is where the KV cache for
# 1200-token continuations starts competing with a second instance on the same
# card.
MAX_BATCH = 16
