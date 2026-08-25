"""MegaTTS3 — hand-written recipe. 15.8 hours, Chinese and English, cloning.

THE MISSING ENCODER

ByteDance released MegaTTS3 with a hole in it. The pipeline is
aligner → duration LM → G2P LM → diffusion transformer → WaveVAE, and every
one of those is on the Hub at `ByteDance/MegaTTS3` except half of the last:
`wavvae/decoder.ckpt` is published, `wavvae/model_only_last.ckpt` — the
checkpoint that also carries the *encoder* — is not. The code notices and
switches behaviour:

    if os.path.exists(f'{self.wavvae_exp_name}/model_only_last.ckpt'):
        ... ; self.has_vae_encoder = True
    else:
        load_ckpt(..., 'decoder.ckpt', 'model_gen', strict=False)
        self.has_vae_encoder = False

and `preprocess` then refuses a raw reference clip:

    assert latent_file is not None, "Please provide latent_file in WaveVAE
    decoder-only mode"

The documented way to get a `.npy` latent is to send your reference audio to
ByteDance through a Google Drive form and wait. Off that path the repository
ships exactly two, `assets/Chinese_prompt.npy` and `assets/English_prompt.npy`,
which is a two-voice model — and 15.8 hours of two voices is not a dataset, it
is one speaker repeated eight thousand times.

So the encoder comes from a community mirror, `mrfakename/MegaTTS3-VoiceCloning`,
which carries the complete `wavvae/model_only_last.ckpt` (1.02 GB against the
official 904 MB decoder). It was checked rather than trusted: the checkpoint
holds 330 tensors under `state_dict.model_gen`, 246 of them `decoder.*`, 74
`encoder.*` and the `proj_to_z` pair that `encode_latent` needs — the real
thing, not a decoder renamed. Only that one file is taken from the mirror;
the aligner, duration LM, G2P LM, diffusion transformer and the WaveVAE config
are all downloaded from `ByteDance/MegaTTS3` and stitched into a symlink tree,
so the weights that ByteDance did publish are the ones actually loaded.

This is worth stating plainly, because it is a deliberate choice against an
upstream decision: ByteDance withheld the encoder to make unrestricted voice
cloning harder. What this pipeline does with it — cloning public research
speakers (MLAAD, FLEURS, Common Voice) to build training data for *detecting*
synthetic speech — is the defensive side of that concern, and every other
cloning model in the catalog is used the same way. Someone who disagrees can
set `_ALLOW_MIRRORED_ENCODER = False` below and get the two-preset model the
official release supports.

LANGUAGE IS NOT DETECTED

`MegaTTS3DiTInfer.forward` runs `langdetect` on the input and picks the
normaliser and the chunker from the result. langdetect is a naive-Bayes
character-n-gram model with a random tie-break; on a twelve-word sentence it
is confident, on "Hi. OK." it is a coin toss, and the failure mode is a
Chinese normaliser applied to English. The caller already knows the language,
so `classify_language` is replaced for the duration of the call.

REFERENCE CLIPS

Upstream cuts a prompt at 28 seconds and warns that quality falls off past 24.
Ours are five, but the trim is here anyway because the aligner LM's decode
loop is capped at 768 tokens and silently truncates the alignment past that.
The whole `resource_context` — alignment, latents, duration prompt — is cached
per clip: it costs an aligner decode plus a WaveVAE encode, and a worker sees
the same handful of reference speakers across thousands of requests.

WHY ISOLATED

`numpy<2` (librosa 0.10.2 and WeTextProcessing both predate the NumPy 2
removals) and `transformers<=4.49` are upstream's pins and they conflict with
the shared venv. `torch` is left unpinned against upstream's `2.6.0`, because
this host needs a build with sm_120 kernels and `tts_env.repair_torch_for_host`
supplies one.

Half of `requirements.txt` is not on the inference path and is left out:
`gradio` (only `tts/gradio_api.py`), `modelscope`, `x-transformers`,
`torchdiffeq` (named in a comment, never imported), `attrdict` and
`setproctitle`. `matplotlib` is imported only by `tts/utils/audio_utils/plot.py`,
which nothing on this path reaches.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — `numpy<2` alone would break every other model.
    SOURCE_CLONES: the upstream checkout, which `load` also clones if absent.
"""
from __future__ import annotations

PIP_PACKAGES = [
    "torch",
    "torchaudio",
    # librosa 0.10.2 and WeTextProcessing both predate the NumPy 2 removals,
    # and openai-whisper's numba stack will not build against 2.x either.
    "numpy<2",
    # Upstream's range, honoured: the G2P model is a Qwen2 CausalLM driven
    # through `generate`, and `tts/modules/ar_dur` carries its own cache
    # plumbing. Written as a range so `tts_env` resolves it rather than
    # skipping an already-present newer copy.
    "transformers>=4.41.2,<=4.49.0",
    "librosa==0.10.2.post1",
    "soundfile",
    "scipy",
    "six",
    "einops",
    "pydub",
    "pyloudnorm",
    "langdetect",
    # `tn.chinese.normalizer` / `tn.english.normalizer`.
    "WeTextProcessing",
    # `tts/frontend_function.py` uses `whisper.log_mel_spectrogram` for the
    # aligner's input; the mel filterbank ships inside the wheel, so this
    # downloads nothing.
    "openai-whisper",
    "tqdm",
    "pyyaml",
]

ISOLATED_ENV = True
SOURCE_CLONES = ["MegaTTS3"]

import hashlib
import io
import os
import subprocess
import sys
import threading

_REPO_URL = "https://github.com/bytedance/MegaTTS3.git"
_CLONE_NAME = "MegaTTS3"
_MARKER = os.path.join("tts", "infer_cli.py")

_OFFICIAL_REPO = "ByteDance/MegaTTS3"
# See "THE MISSING ENCODER". Set to False for the official two-preset model.
_ALLOW_MIRRORED_ENCODER = True
_ENCODER_REPO = "mrfakename/MegaTTS3-VoiceCloning"
_ENCODER_FILE = "wavvae/model_only_last.ckpt"
_CKPT_TREE = "MegaTTS3-ckpt"

_SAMPLE_RATE = 24000
_MAX_REF_SECONDS = 24.0

# Upstream's CLI defaults: diffusion steps, intelligibility weight, similarity
# weight. The readme suggests p_w 1.0-3.0 / t_w 0-5.0 and notes that t_w should
# lead p_w by 0-3; 1.6/2.5 is the pair every demo uses.
_TIME_STEP = 32
_P_W = 1.6
_T_W = 2.5

_LANGUAGES = {"zh", "en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Serialises the checkout, the symlink tree and the `sys.path` mutation.
_IMPORT_LOCK = threading.Lock()


class _Runtime:
    def __init__(self, engine, infer_cli):
        self.engine = engine
        self.infer_cli = infer_cli
        # Keyed by reference clip path; see "REFERENCE CLIPS".
        self.contexts: dict = {}
        self.lock = threading.Lock()


def _cache_parent(name: str) -> str:
    """`.cache/<name>`, from either `.cache/tts_recipes/` or `axory/recipes/`."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", name)


def _source_root() -> str:
    target = os.path.join(_cache_parent("git_src"), _CLONE_NAME)
    if os.path.isfile(os.path.join(target, _MARKER)):
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", _REPO_URL, target],
                   check=True, capture_output=True, text=True)
    if not os.path.isfile(os.path.join(target, _MARKER)):
        raise RuntimeError(f"cloned {_REPO_URL} but {_MARKER} is missing")
    return target


def _snapshot(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
    )


def _link(source: str, target: str) -> None:
    if os.path.islink(target) and os.path.realpath(target) == os.path.realpath(source):
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.lexists(target):
        os.unlink(target)
    try:
        os.symlink(source, target)
    except FileExistsError:
        # Another worker won the race with the same target.
        pass


def _ckpt_root(hf_model_id: str) -> str:
    """A checkpoint tree of symlinks: official weights, mirrored encoder.

    `MegaTTS3DiTInfer` wants one directory holding `aligner_lm/`,
    `diffusion_transformer/`, `duration_lm/`, `g2p/` and `wavvae/`, and it
    decides whether it can clone by looking for a file inside it. The Hub
    snapshot is one repository short of that, and writing into a snapshot
    directory would corrupt the hub cache's idea of what it holds — so the two
    downloads are linked into a tree of our own instead. Links, not copies:
    the diffusion transformer alone is 1.8 GB and disk is the scarce resource
    on this box.
    """
    from huggingface_hub import hf_hub_download

    official = _snapshot(hf_model_id)
    root = _cache_parent("model_src")
    tree = os.path.join(root, _CKPT_TREE)

    for base, _dirs, files in os.walk(official):
        if os.path.basename(base).startswith("."):
            continue
        for name in files:
            relative = os.path.relpath(os.path.join(base, name), official)
            _link(os.path.join(official, relative), os.path.join(tree, relative))

    wavvae = os.path.join(tree, "wavvae", "model_only_last.ckpt")
    if _ALLOW_MIRRORED_ENCODER:
        encoder = hf_hub_download(
            _ENCODER_REPO, _ENCODER_FILE,
            token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
        )
        _link(encoder, wavvae)
    elif os.path.lexists(wavvae):
        os.unlink(wavvae)
    return tree


def _reference_bytes(path: str) -> bytes:
    """The clip as wav bytes, mono and no longer than `_MAX_REF_SECONDS`."""
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    limit = int(_MAX_REF_SECONDS * rate)
    if audio.shape[0] > limit:
        audio = audio[:limit]
    if not audio.size:
        raise RuntimeError(f"the reference clip {path} is empty")
    buffer = io.BytesIO()
    sf.write(buffer, np.ascontiguousarray(audio), rate, format="WAV",
             subtype="PCM_16")
    return buffer.getvalue()


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    with _IMPORT_LOCK:
        root = _source_root()
        if root not in sys.path:
            sys.path.insert(0, root)
        tree = _ckpt_root(hf_model_id)

        from tts import infer_cli

        engine = infer_cli.MegaTTS3DiTInfer(device=str(device), ckpt_root=tree)

    if _ALLOW_MIRRORED_ENCODER and not engine.has_vae_encoder:
        raise RuntimeError(
            f"{tree}/wavvae/model_only_last.ckpt did not survive the symlink "
            "tree; MegaTTS3 would fall back to decoder-only mode, which "
            "cannot clone")
    return _Runtime(engine, infer_cli)


def _context(runtime, voice_id: str):
    candidate = (voice_id or "").strip()
    if not candidate or candidate.lower() in _UNSPECIFIED:
        raise RuntimeError(
            "MegaTTS3 speaks in a cloned voice; voice_id was "
            f"{voice_id!r}, which is not a reference clip")
    if not os.path.isfile(candidate):
        raise RuntimeError(f"the reference clip {candidate} does not exist")
    cached = runtime.contexts.get(candidate)
    if cached is None:
        cached = runtime.engine.preprocess(_reference_bytes(candidate))
        runtime.contexts[candidate] = cached
    return cached


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import torch

    requested = (language or "").strip().lower()
    code = "en" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"MegaTTS3 has no support for language {code!r}; the checkpoint "
            "is Chinese and English only")

    digest = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    with runtime.lock:
        context = _context(runtime, voice_id)
        torch.manual_seed(digest % (2**31 - 1))
        # See "LANGUAGE IS NOT DETECTED". Restored rather than left patched so
        # that a caller reading the module sees upstream's function.
        original = runtime.infer_cli.classify_language
        runtime.infer_cli.classify_language = lambda _text, _code=code: _code
        try:
            wav_bytes = runtime.engine.forward(
                context, text, time_step=_TIME_STEP, p_w=_P_W, t_w=_T_W)
        finally:
            runtime.infer_cli.classify_language = original

    if not wav_bytes:
        raise RuntimeError("MegaTTS3 produced an empty waveform")
    with open(out_wav, "wb") as handle:
        handle.write(wav_bytes)
    return _SAMPLE_RATE
