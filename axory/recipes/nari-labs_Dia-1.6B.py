"""Dia 1.6B — hand-written recipe.

Three separate things defeat the generic tiers here, and none of them is
guessable from the model card.

1.  `nari-labs/Dia-1.6B` cannot be loaded by anything. Its `config.json` is the
    project's own pydantic schema (`data`/`model`/`training`/`version`), not a
    `transformers` config: there is no `model_type`, so `Auto*` has nothing to
    dispatch on, and the `dia` package's own loader — which is the only other
    reader of that format — has since moved to a schema with `encoder_config`
    and now rejects the checkpoint it was written for. The weights the tooling
    can actually read live in `nari-labs/Dia-1.6B-0626`, a straight re-export of
    the same model, so that is what `load` fetches whichever id it is handed.

2.  `pip install dia` is a trap, which is why this recipe installs nothing of
    the sort. The project pins `torch==2.6.0`; in the shared venv the
    constraints file refuses the downgrade, and in an isolated venv it succeeds
    and installs a torch with no sm_120 kernels, i.e. one that cannot run on
    this host's Blackwell cards at all. Since transformers 4.53 ships Dia
    natively, none of that is needed.

3.  The audio tokenizer is a DAC decoder and `DiaProcessor` leaves it on the
    CPU. Every `batch_decode` on this host then dies in a CPU convolution —
    not an exception, a SIGFPE that takes the worker process with it. Moving it
    onto the model's device is both the fix and the faster path.

CLONING. Dia is a prompt-continuation model: it is handed the reference audio
*and* the reference transcript, and generates the continuation. Give it the
audio alone and it has no way to tell which part of what it hears has already
been said, so it stops almost immediately — on a 19-word sentence, three cloned
attempts came back at 0.86, 1.54 and 2.90 seconds against 5.17-6.26 seconds for
the same text unprompted. Every one of those would be a rejected clip.

The transcripts do exist: MLAAD's `pretrain-real/<lang>/meta.csv` carries them
for the VoxPopuli and FLEURS rows, and `axory.refspeakers` writes the one
belonging to a clip into a `.txt` sidecar next to it. So this recipe clones when
the sidecar is there and invents a voice per call when it is not — the latter
still being a perfectly good mode, just one with no control over the speaker.

BATCHING. `DiaProcessor.__call__` already takes a list of texts and a list of
prompt clips, and `batch_decode` already loops per item, so `synthesize_batch`
is mostly a matter of not throwing that away. Two details decide whether it is
correct rather than merely fast.

A batch is either cloned or not — `audio` is all-or-nothing for one call — so
the requests are split into exactly two groups and each is generated on its own.
Two, not one per reference: within the cloned group the feature extractor
LEFT-pads every prompt to the longest one and fills the pad with BOS, so
generation starts at the same index for every item regardless of how long its
own reference was, which is exactly what the single scalar `audio_prompt_len`
assumes. Grouping by reference path instead would be equally correct and would
usually fragment a batch of sixteen into sixteen batches of one, because the
planner picks a speaker per clip.

The token budget becomes the group's longest, since `generate` takes one. That
over-serves the short utterances, but Dia stops at EOS and `batch_decode` trims
each sequence at its own pad run, so the cost is decode steps, not clipped or
padded audio.
"""
# Every one of these is already in the shared venv and none is pinned here, so
# `ensure_pip` filters the lot out before it reaches the protected-package
# check. They are listed because they are what the recipe imports.
PIP_PACKAGES = ["transformers", "torch", "soundfile", "numpy"]


import os

import soundfile as sf

# The checkpoint in `transformers` layout. The original 1.6B repo predates that
# support and carries a config no current loader accepts; see the docstring.
_TRANSFORMERS_REPO = "nari-labs/Dia-1.6B-0626"

# DAC frames per second of audio at 44.1 kHz, which is the unit `max_new_tokens`
# counts in. Used to turn a text length into a generation budget.
_FRAMES_PER_SECOND = 86

# Speaking rate assumed when sizing that budget: 150 wpm, the same figure the
# corpus planner uses to convert hours into words.
_WORDS_PER_SECOND = 2.5

# Slack on the estimate. Dia paces itself and a tight cap truncates mid-word;
# generation stops at EOS well before this in practice, so the cost of being
# generous is nothing but the occasional long tail.
_BUDGET_SLACK = 1.6

# Hard bounds on that budget, in frames: ~2 s and ~12 s. The upper bound is what
# stops a degenerate sample from running for minutes.
_MIN_NEW_TOKENS = 172
_MAX_NEW_TOKENS = 1024

# Sampling, from the model card.
_GUIDANCE_SCALE = 3.0
_TEMPERATURE = 1.8
_TOP_P = 0.90
_TOP_K = 45

# The recipe protocol's "the caller did not say" values.
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Ceiling for `synthesize_batch`, and the top of the smoke ladder. Dia runs
# classifier-free guidance, so the forward pass is already twice the nominal
# batch, and a cloned batch carries a prompt prefix of a few hundred frames per
# item on top of the ~1024 it may generate. Measured cloned on one card: RTF
# 1.46 at batch 1, 5.32 at 4, 9.10 at 8, 12.0 at 16, 16.8 at 32. Still rising at
# 32, but that is a batch of 64 through the model once guidance is counted, and
# the ladder tops out there anyway.
MAX_BATCH = 32


class _Runtime:
    def __init__(self, processor, model, sample_rate):
        self.processor = processor
        self.model = model
        self.sample_rate = sample_rate
        # Reading and resampling a prompt clip costs more than generating a
        # short one, and a worker reuses a handful of references across
        # thousands of requests.
        self.prompts: dict = {}


def load(hf_model_id: str, device: str):
    import torch
    from transformers import AutoProcessor, DiaForConditionalGeneration

    # `torch.backends.mkldnn` is already disabled in the pipeline's workers, but
    # a recipe is also loaded by bare probes and by `axory resolve`, and the DAC
    # decoder below is exactly the convolution that faults.
    torch.backends.mkldnn.enabled = False

    repo = _TRANSFORMERS_REPO if hf_model_id.startswith("nari-labs/Dia") else hf_model_id
    on_gpu = str(device).startswith("cuda")
    dtype = torch.float16 if on_gpu else torch.float32
    target = device if on_gpu else "cpu"

    processor = AutoProcessor.from_pretrained(repo)
    model = DiaForConditionalGeneration.from_pretrained(repo, dtype=dtype)
    model = model.to(target).eval()
    # The processor holds its own DAC model, which `from_pretrained` never moves.
    processor.audio_tokenizer.to(target)
    return _Runtime(processor, model, int(processor.feature_extractor.sampling_rate))


def _reference(voice_id: str):
    """(clip path, transcript), or (None, "") when this call is not a clone.

    Both halves or neither: audio without text is the failure mode described in
    the module docstring, so a clip whose sidecar is missing is declined rather
    than used badly. Kept free of any `axory` import — recipes run in isolated
    virtualenvs where only their own `PIP_PACKAGES` exist.
    """
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        return None, ""
    if not os.path.isfile(candidate):
        return None, ""
    sidecar = os.path.splitext(candidate)[0] + ".txt"
    if not os.path.isfile(sidecar):
        return None, ""
    try:
        with open(sidecar, encoding="utf-8") as handle:
            transcript = handle.read().strip()
    except OSError:
        return None, ""
    return (candidate, transcript) if transcript else (None, "")


def _prompt_audio(runtime, path: str):
    """The reference clip as mono float32 at the feature extractor's rate."""
    if path in runtime.prompts:
        return runtime.prompts[path]

    import numpy as np

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if rate != runtime.sample_rate:
        # Linear resampling, deliberately: the clip is a speaker reference that
        # is about to be quantised to 86 Hz DAC frames, and pulling scipy or
        # torchaudio into every recipe for a difference nothing downstream can
        # hear is not a trade worth making.
        duration = samples.shape[0] / float(rate)
        target_n = int(duration * runtime.sample_rate)
        samples = np.interp(
            np.linspace(0.0, duration, target_n, endpoint=False),
            np.arange(samples.shape[0]) / float(rate),
            samples,
        ).astype("float32")
    runtime.prompts[path] = samples
    return samples


def _token_budget(text: str) -> int:
    """How many DAC frames this text should be allowed to take."""
    seconds = max(len(text.split()), 1) / _WORDS_PER_SECOND
    frames = int(seconds * _FRAMES_PER_SECOND * _BUDGET_SLACK)
    return max(_MIN_NEW_TOKENS, min(_MAX_NEW_TOKENS, frames))


def _tagged(line: str) -> str:
    """Dia reads its input as a script; an untagged line parses as an empty turn."""
    stripped = line.strip()
    return stripped if stripped.startswith("[S") else f"[S1] {stripped}"


def _generate(runtime, prompts, references, budget):
    """One `generate` + `batch_decode` over a uniform group.

    `references` is either a list of clip paths or a list of `None`s — never a
    mix, because `audio` is a whole-call argument.
    """
    import torch

    cloned = references[0] is not None
    call = {"text": list(prompts), "padding": True, "return_tensors": "pt"}
    if cloned:
        call["audio"] = [_prompt_audio(runtime, path) for path in references]

    inputs = runtime.processor(**call).to(runtime.model.device)
    # How many decoder frames belong to the prompt, so the prompt's own audio
    # can be cut back off the result. Without this the clip starts by replaying
    # the reference. Uniform across the group: the prompts are left-padded to
    # the longest, so every item's generation starts at the same index.
    prompt_frames = int(inputs["decoder_input_ids"].shape[1]) if cloned else None

    with torch.inference_mode():
        output = runtime.model.generate(
            **inputs,
            max_new_tokens=budget,
            guidance_scale=_GUIDANCE_SCALE,
            temperature=_TEMPERATURE,
            top_p=_TOP_P,
            top_k=_TOP_K,
        )

    return runtime.processor.batch_decode(output, audio_prompt_len=prompt_frames)


def _run(runtime, texts, out_wavs, voice_ids) -> list:
    """Speak every text, cloned group and uncloned group each in one pass.

    A clip that decoded to nothing is left without a file rather than failing
    its neighbours; only a call in which *nothing* was written raises, which is
    what keeps `synthesize` — this function with a list of one — still throwing
    on failure.
    """
    import numpy as np

    # index -> (script, reference); the two groups are then index lists into it.
    prepared = []
    for text, voice_id in zip(texts, voice_ids):
        reference, transcript = _reference(voice_id)
        prompt = _tagged(text)
        if reference is not None:
            # The prompt's own transcript comes first and the new text follows,
            # as one script; this is the only signal Dia gets about where the
            # audio it was handed stops.
            prompt = f"{_tagged(transcript)}{prompt}"
        prepared.append((prompt, reference))

    groups = [
        [i for i, (_, ref) in enumerate(prepared) if ref is None],
        [i for i, (_, ref) in enumerate(prepared) if ref is not None],
    ]

    rates = [None] * len(texts)
    first_error = ""
    for group in groups:
        if not group:
            continue
        decoded = _generate(
            runtime,
            [prepared[i][0] for i in group],
            [prepared[i][1] for i in group],
            max(_token_budget(texts[i]) for i in group),
        )
        for position, index in enumerate(group):
            waveform = decoded[position] if position < len(decoded) else None
            samples = np.asarray(
                waveform if waveform is not None else [], dtype="float32"
            ).squeeze()
            if samples.size == 0:
                first_error = first_error or "Dia produced an empty waveform"
                continue
            sf.write(out_wavs[index], samples, runtime.sample_rate)
            rates[index] = runtime.sample_rate

    if not any(rates):
        raise RuntimeError(first_error or "Dia produced no audio")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    # `language` is unused: Dia is English-only and takes no language argument.
    # Keeping it off other languages is the catalog's job.
    del language
    return _run(runtime, [text], [out_wav], [voice_id])[0]


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    del languages
    texts = list(texts)
    return _run(runtime, texts, list(out_wavs),
                list(voice_ids or ["default"] * len(texts)))
