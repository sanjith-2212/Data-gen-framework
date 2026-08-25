"""ChatTTS — hand-written recipe. 37.9 hours in English and Chinese.

The automated attempts all failed with `AttributeError: 'Chat' object has no
attribute 'load_models'` — a method that existed in a 2024 release and was
renamed to `load` long ago. The card still shows the old call, which is why
every LLM attempt reproduced it.

`2Noise/ChatTTS` also ships no `config.json` a `transformers` Auto class could
read: it is five separate checkpoints (GPT, DVAE, decoder, vocos, embed) plus a
YAML, downloaded together and assembled by `ChatTTS.Chat`. The package is not on
PyPI under that name, so it comes from the source clone that `source_clone_dirs()`
puts on the worker's path, and `PIP_PACKAGES` lists what the clone imports.

TEXT REFINEMENT IS OFF, and that is the one substantive decision here.
`infer(skip_refine_text=False)` — the default — runs the transcript through a
second language model that rewrites it with prosody control tokens and is free
to insert `[laugh]`, `[uv_break]` and pauses. That is the right default for a
chat demo and wrong for us: the dataset pairs each clip with the exact
transcript it was generated from, and a model that adds a laugh to the audio
has broken that pairing silently. `params_infer_code.prompt="[speed_5]"` keeps
the speaking-rate control, which is applied to the code model directly and does
not touch the text.

Text normalisation is left on but has no effect: `ChatTTS.norm.Normalizer` is an
empty registry until something calls `register`, and the things that do — the
`WeTextProcessing`/`nemo_text_processing` normalisers in the repo's examples —
need a `pynini` source build we are not paying for in every worker env. Our
corpus text is already normalised.

VOICE DIVERSITY. ChatTTS has no preset speakers at all; a voice is a sampled
latent, and `sample_random_speaker()` returns a fresh one on every call. Left
alone that would give a different speaker for every clip, which sounds like
diversity but is not: it makes the dataset a set of 37.9 hours of one-clip
speakers, with no within-speaker variation for a detector to learn against. So a
fixed pool of speakers is drawn once at load, under an explicit seed, and the
clip's text picks one — the same trade the Piper and MeloTTS recipes make, and
reproducible across a resume for the same reason.

The catalog marks this row `voice=D~`: the tilde is the note that the speaker is
sampled rather than cloned from our reference audio. ChatTTS can encode a
reference clip (`sample_audio_speaker`), but only through its own DVAE at 24 kHz
and with no transcript conditioning, and the result is markedly weaker than the
sampled latents. The sampled pool is the honest choice for this model.

THE CHECKPOINTS ARE FETCHED HERE, NOT BY `Chat.load`. `load(source=
"huggingface")` calls `get_latest_modified_file` on
`~/.cache/huggingface/hub/models--2Noise--ChatTTS/snapshots` and, if that finds
*anything*, uses it and never downloads. A snapshot directory that the disk
guard has partially evicted — which is normal here, the guard runs on a 250 GB
disk between models — therefore looks complete and fails deep inside `_load`
with `FileNotFoundError: .../asset/Vocos.safetensors`. That is exactly how
resolve pass 3 lost this row. `snapshot_download` re-materialises whatever is
missing, honours `HF_TOKEN`, and returns the one directory we then read from,
so neither problem can recur.

THE `transformers` FLOOR IS THE CLONE'S, NOT OURS. Every other isolated env here
settled on `transformers==4.51.3`, and copying that number across was wrong:
`ChatTTS/model/gpt.py:188` reads `past_key_values.layers`, and `DynamicCache`
grew a `.layers` list only in the 4.54 cache refactor. Before that the storage is
`key_cache`/`value_cache`, so 4.51.3 loads the model, builds the GPT, and dies on
the first generation step with `AttributeError: 'DynamicCache' object has no
attribute 'layers'` — which is what resolve pass 5 recorded. `requirements.txt`
still says `transformers>=4.41.1`, a floor the code stopped honouring; the clone
tracks main and main assumes the new API. Written as a range rather than a pin
because `tts_env._satisfied` skips installation for a *name-only* requirement, so
a bare `transformers` would leave whatever the env already had — the 4.51.3 that
is the bug. Capped below 5.0: that major moves things this recipe has not been
run against, and nothing here needs it.

`_load` is called directly rather than `load`, because `load`'s only job beyond
`_load` is that snapshot guesswork. The alternative, `source="custom"`, would
verify sha256s against `ChatTTS/res/sha256_map.json` — appealing, but it pins
this recipe to one upstream revision of the weights and returns a bare `False`
when they move, and the failure we actually need to defend against is a missing
file, which is checked below.
"""
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "numba",
    "scipy",
    "soundfile",
    "safetensors",
    "tqdm",
    "requests",
    "omegaconf",
    "huggingface-hub",
    "vector_quantize_pytorch",
    "vocos",
    "pybase16384",
    "av",
    "pydub",
    # See "THE `transformers` FLOOR IS THE CLONE'S, NOT OURS".
    "transformers>=4.56.0,<5.0",
]

ISOLATED_ENV = True

import hashlib
import os

SAMPLE_RATE = 24000

# Everything `Chat._load` opens, relative to the snapshot root. Kept here only
# to fail with a useful message before the model starts building modules on the
# GPU; the authoritative list is `ChatTTS.config.Path`, which is what is
# actually passed in.
_REQUIRED = (
    "asset/Vocos.safetensors",
    "asset/DVAE.safetensors",
    "asset/Decoder.safetensors",
    "asset/Embed.safetensors",
    "asset/gpt/config.json",
    "asset/gpt/model.safetensors",
    "asset/tokenizer/tokenizer.json",
)

# How many latent voices to draw at load. Large enough that no single speaker
# dominates 37.9 hours, small enough that each one gets tens of minutes.
_SPEAKER_POOL = 48

# Fixed so a restarted worker draws the same pool. Any value works; what matters
# is that it is written down rather than left to the ambient RNG state.
_SPEAKER_SEED = 20240601

# Speaking-rate token. Handed to the code model, not to the text refiner, so it
# does not alter the transcript.
_SPEED_PROMPT = "[speed_5]"


class _Runtime:
    def __init__(self, chat, speakers):
        self.chat = chat
        self.speakers = speakers


def _snapshot(hf_model_id: str) -> str:
    """A complete local snapshot of the checkpoints, repairing an evicted one.

    `.pt` files are excluded: the repo carries both formats for every module
    and `ChatTTS.config.Path` names only the safetensors, so fetching the rest
    would double the download for nothing on a disk we are already rationing.
    """
    if os.path.isdir(hf_model_id):
        root = os.path.abspath(hf_model_id)
    else:
        from huggingface_hub import snapshot_download

        root = snapshot_download(
            repo_id=hf_model_id,
            allow_patterns=["config/*", "asset/*.safetensors", "asset/*/*"],
            token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
        )

    missing = [name for name in _REQUIRED
               if not os.path.isfile(os.path.join(root, name))]
    if missing:
        raise RuntimeError(
            f"{hf_model_id} snapshot at {root} is missing {', '.join(missing)}"
        )
    return root


def load(hf_model_id: str, device: str):
    from dataclasses import asdict

    import torch

    torch.backends.mkldnn.enabled = False

    import ChatTTS

    root = _snapshot(hf_model_id)
    chat = ChatTTS.Chat()
    # See the docstring: `Chat.load` would re-derive this directory by guessing
    # at the Hub cache, which is the bug. `_load` swallows nothing but reports
    # success as a bool, so the failure has to be raised here or the pool would
    # keep a half-loaded instance and every clip would fail one by one.
    paths = {
        field: os.path.join(root, value)
        for field, value in asdict(chat.config.path).items()
    }
    if not chat._load(device=torch.device(device), compile=False, **paths):
        raise RuntimeError(f"ChatTTS could not load {hf_model_id} from {root}")

    # Drawn under a fixed seed and restored afterwards: leaving the global RNG
    # where the sampling left it would make the first clip of a run depend on
    # how many speakers were drawn, which is exactly the kind of hidden coupling
    # that makes a "reproducible" pipeline not one.
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(_SPEAKER_SEED)
        speakers = [chat.sample_random_speaker() for _ in range(_SPEAKER_POOL)]
    finally:
        torch.random.set_rng_state(state)

    return _Runtime(chat, speakers)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import numpy as np
    import soundfile as sf

    import ChatTTS

    # No cloning; see the docstring. `language` is unused because the only
    # consumer of it is the normaliser registry, which is empty.
    del voice_id, language

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    speaker = runtime.speakers[digest % len(runtime.speakers)]

    wavs = runtime.chat.infer(
        text,
        skip_refine_text=True,
        params_infer_code=ChatTTS.Chat.InferCodeParams(
            spk_emb=speaker, prompt=_SPEED_PROMPT, show_tqdm=False,
        ),
        params_refine_text=ChatTTS.Chat.RefineTextParams(show_tqdm=False),
    )
    if not wavs:
        raise RuntimeError("ChatTTS returned no audio")

    # `split_text=True` (the default) already concatenates the per-sentence
    # pieces into one array, but the return type is a list either way.
    samples = np.concatenate([np.asarray(w).reshape(-1) for w in wavs]).astype("float32")
    if samples.size == 0:
        raise RuntimeError("ChatTTS produced an empty waveform")
    sf.write(out_wav, samples, SAMPLE_RATE)
    return SAMPLE_RATE
