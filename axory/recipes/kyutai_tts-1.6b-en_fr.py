"""Kyutai TTS (Moshi / delayed streams) — hand-written recipe. 8.4 hours, en + fr.

WHICH CHECKPOINT, AND WHY NOT MOSHIKO. The sheet's row says "Moshi / Kyutai" and
the obvious reading is `kyutai/moshiko-pytorch-bf16`. That model cannot do this
job: moshiko and moshika are full-duplex *dialogue* models. They consume a
user's audio stream and answer in their own voice, and nothing in the checkpoint
takes a script — there is no text input to condition on, so "read this sentence"
is not an operation they have. Kyutai's actual TTS release is
`kyutai/tts-1.6b-en_fr`: the same Moshi architecture (Mimi codec, hierarchical
transformer, 12.5 Hz frames) trained with delayed streams modelling so that a
text stream drives the audio stream. That is the model the row was asking for,
and it is what the catalog now points at.

PRESET, NOT CLONE. Cloning is possible in principle but Kyutai deliberately did
not release the voice *encoder*; what they published instead is
`kyutai/tts-voices`, 901 pre-computed conditioning embeddings (256 KB each).
`get_voice_path` fetches one by name and `make_condition_attributes` turns it
into the `speaker_wavs` condition. So the framework's reference-clip machinery
has nothing to bite on here and this is a preset-voice model, with the variety
coming from the size of the pool rather than from mlaad references.

The pool is discovered at load time rather than hard-coded, by listing the voice
repo and keeping the files that end in this checkpoint's `voice_suffix`
(`.1e68beda@240.safetensors` for the current release). Hard-coding 432 names
would be a list that silently rots the next time Kyutai re-exports the
embeddings under a new signature; asking the checkpoint what suffix it wants
cannot rot. Voices are bucketed by language from their directory:

    en  ears/ (153) + vctk/ (106) + expresso/ (103) = 362
    fr  cml-tts/fr/ (70)

`voice-donations/` (456) is skipped on purpose. It is a public submission pool
with no language labels at all — the names range from `Alejandro_espanol_latino`
to `Hugo_the_frenchie` to four-hex-digit anonymous ids — and a Spanish or Hindi
speaker's timbre reading English text is not a defect but it is not something to
serve unlabelled either. `alba-mackenna/` (4) and `unmute-prod-website/` (9) are
skipped for the same reason plus their size.

LANGUAGES. en and fr, and genuinely only those two: the text tokenizer is
`tokenizer_spm_8k_en_fr_audio.model`, an 8k SentencePiece trained on the two
languages. Anything else raises by name, which the runner records as a
per-language skip.

CFG. This checkpoint was trained with CFG *distillation*, which upstream's own
driver detects via `valid_cfg_conditionings` and handles by setting the model's
`cfg_coef` to 1.0 and passing the real coefficient (2.0) into the conditioning
instead — running the two-forward-pass CFG on a distilled model raises. The same
branch also flips `cfg_is_no_text`/`cfg_is_no_prefix` off. That logic is decided
once at load and cached on the runtime.

RUNAWAY GENERATION. `TTSModel.max_gen_length` defaults to 30000 steps, which at
12.5 Hz is forty minutes of audio for one clip. Nothing here wants more than
eleven seconds, and a model that fails to reach its end-of-script state would
otherwise wedge a worker for the whole of it. `_step_budget` sizes the loop from
the text — the same 0.40 s/word rule `axory.audio.expected_speech_sec` uses to
judge the result — so a runaway stops at roughly two and a half times the
expected length instead of at forty minutes. A clip that hits the cap comes back
untrimmed (`end_steps[0]` is None) and is rejected downstream as `longer_than_text`.

WHY ISOLATED, AND WHY `--no-deps`. `moshi==0.2.11` pins `torch<2.8`. This host is
sm_120 (Blackwell) and needs the torch that `tts_env.repair_torch_for_host`
installs, which is well past that pin, so the pin has to not be enforced —
hence `--no-deps` and moshi's real imports listed out by hand. Dropped from that
list: `sounddevice` and `aiohttp` (the live client and server, not the model),
`bitsandbytes` (imported inside `QLinear.__init__`, and nothing here quantizes),
and `pytest`. `sphn` stays: `moshi/models/tts.py` imports it at module scope.
"""
PIP_PACKAGES = [
    # Unpinned so `repair_torch_for_host` can swap in a build with sm_120
    # kernels; see "WHY ISOLATED" above.
    "torch",
    "moshi==0.2.11 --no-deps",
    # moshi's real runtime imports, minus the ones only its client/server use.
    "numpy",
    "safetensors",
    "huggingface-hub",
    "einops",
    "sentencepiece",
    "sphn",
]

ISOLATED_ENV = True

# Nothing is imported from a checkout; moshi is a published package. Named
# explicitly so this worker does not get every clone under `.cache/git_src` on
# its path.
SOURCE_CLONES = []

import hashlib
import os
import threading

_DEFAULT_REPO = "kyutai/tts-1.6b-en_fr"
_VOICE_REPO = "kyutai/tts-voices"

# The dialogue checkpoints, which the catalog no longer offers but which an old
# cached resolution might still hand us. Redirected rather than failed: they
# have no TTS entry point, so there is nothing else useful to do with them.
_NOT_TTS = ("moshiko", "moshika")

# Voice directory -> language. See "PRESET, NOT CLONE" for what is left out.
_VOICE_POOLS = {
    "en": ("ears/", "vctk/", "expresso/"),
    "fr": ("cml-tts/fr/",),
}

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Upstream `moshi-tts` defaults, kept as-is: they are what the checkpoint was
# tuned and demoed with.
_N_Q = 32
_TEMP = 0.6
_CFG_COEF = 2.0
_PADDING_BETWEEN = 1

# Runaway guard; see "RUNAWAY GENERATION". 12.5 frames a second, and the same
# seconds-per-word figure `axory.audio` judges the output by. Restated here
# rather than imported because this recipe runs in its own interpreter.
_FRAME_RATE = 12.5
_SEC_PER_WORD = 0.40
_STEP_BUDGET_FACTOR = 2.5
_STEP_BUDGET_FLOOR = 125  # ten seconds, so a two-word clip still has room


class _Runtime:
    def __init__(self, tts, pools, cfg_conditioning, cfg_is_no_text,
                 cfg_is_no_prefix):
        self.tts = tts
        self.pools = pools
        self.cfg_conditioning = cfg_conditioning
        self.cfg_is_no_text = cfg_is_no_text
        self.cfg_is_no_prefix = cfg_is_no_prefix
        self.voice_paths: dict = {}
        self.lock = threading.Lock()

    def voice_path(self, name: str):
        """Resolve (downloading once) a voice name to a local embedding file."""
        cached = self.voice_paths.get(name)
        if cached is None:
            cached = self.tts.get_voice_path(name)
            self.voice_paths[name] = cached
        return cached


def _step_budget(text: str) -> int:
    words = sum(1 for word in text.split() if any(ch.isalnum() for ch in word))
    steps = int(words * _SEC_PER_WORD * _STEP_BUDGET_FACTOR * _FRAME_RATE)
    return max(_STEP_BUDGET_FLOOR, steps)


def _discover_voices(tts) -> dict:
    from huggingface_hub import HfApi

    suffix = tts.voice_suffix
    if not suffix:
        # `from_checkpoint_info` blanks the suffix for a single-speaker model,
        # and every file in the repo would then "match". Nothing below is
        # meaningful in that case.
        raise RuntimeError(
            "this Kyutai checkpoint is not multi-speaker; it has no voice "
            "embeddings to choose from")

    names = [
        name[: -len(suffix)]
        for name in HfApi().list_repo_files(_VOICE_REPO)
        if name.endswith(suffix)
    ]
    pools = {}
    for language, prefixes in _VOICE_POOLS.items():
        # Sorted so the hash below lands on the same voice whatever order the
        # Hub happened to list the repo in.
        pool = sorted(n for n in names if n.startswith(prefixes))
        if pool:
            pools[language] = pool
    if not pools:
        raise RuntimeError(
            f"no voice embeddings in {_VOICE_REPO} carry the suffix {suffix!r}")
    return pools


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    from moshi.models.loaders import CheckpointInfo
    from moshi.models.tts import TTSModel

    repo = (hf_model_id or "").strip() or _DEFAULT_REPO
    if any(marker in repo for marker in _NOT_TTS):
        repo = _DEFAULT_REPO

    checkpoint = CheckpointInfo.from_hf_repo(repo)
    tts = TTSModel.from_checkpoint_info(
        checkpoint, n_q=_N_Q, temp=_TEMP, cfg_coef=_CFG_COEF,
        device=str(device), dtype=torch.bfloat16)

    # See "CFG" above: a distilled checkpoint takes the coefficient as
    # conditioning and raises if asked to run real two-pass CFG.
    cfg_conditioning = None
    cfg_is_no_text = True
    cfg_is_no_prefix = True
    if tts.valid_cfg_conditionings:
        cfg_conditioning = tts.cfg_coef
        tts.cfg_coef = 1.0
        cfg_is_no_text = False
        cfg_is_no_prefix = False

    runtime = _Runtime(tts, _discover_voices(tts), cfg_conditioning,
                       cfg_is_no_text, cfg_is_no_prefix)
    # One voice fetched eagerly, so a broken voice repo fails at load — where
    # the pool can retire the instance — rather than mid-batch.
    first = "en" if "en" in runtime.pools else sorted(runtime.pools)[0]
    runtime.voice_path(runtime.pools[first][0])
    return runtime


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    # No cloning: the voice encoder was never released, so a reference clip
    # path would be meaningless here. See "PRESET, NOT CLONE".
    del voice_id

    import torch
    import sphn

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    pool = runtime.pools.get(code)
    if not pool:
        raise RuntimeError(
            f"Kyutai TTS has no voices for language {code!r}; this checkpoint "
            f"is English and French only")

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    voice = runtime.voice_path(pool[digest % len(pool)])

    tts = runtime.tts
    mimi = tts.mimi
    with runtime.lock:
        torch.manual_seed(digest % (2**31 - 1))
        tts.max_gen_length = _step_budget(text)
        entries = tts.prepare_script([text], padding_between=_PADDING_BETWEEN)
        attributes = tts.make_condition_attributes(
            [voice], cfg_coef=runtime.cfg_conditioning)
        result = tts.generate(
            [entries], [attributes],
            cfg_is_no_prefix=runtime.cfg_is_no_prefix,
            cfg_is_no_text=runtime.cfg_is_no_text)

        # The first `delay_steps` frames are the text/audio offset and hold no
        # speech. Codebook 0 is the text stream, so only `[:, 1:]` is audio.
        chunks = []
        with torch.no_grad(), mimi.streaming(1):
            for frame in result.frames[tts.delay_steps:]:
                chunks.append(mimi.decode(frame[:, 1:]))

    if not chunks:
        raise RuntimeError("Kyutai TTS produced no audio frames")

    wav = torch.cat(chunks, dim=-1)
    end_step = result.end_steps[0]
    if end_step is None:
        # The script was never fully consumed — the step budget ran out. Keep
        # what there is; `axory.audio.validate` will reject it against the text.
        length = wav.shape[-1]
    else:
        length = int(mimi.sample_rate * (end_step + tts.final_padding)
                     / mimi.frame_rate)
        length = max(1, min(length, wav.shape[-1]))

    audio = wav[0, :, :length].clamp(-1, 1).float().cpu().numpy()
    sphn.write_wav(out_wav, audio, mimi.sample_rate)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
        raise RuntimeError("Kyutai TTS wrote no audio")
    return int(mimi.sample_rate)
