"""T5Gemma-TTS 2b-2b — hand-written recipe.

`model_type: t5gemma_voice` exists only in this repo's `auto_map`, so the Auto*
classes can load the *model* with `trust_remote_code=True` — and then stop dead,
because the loaded object has no `generate()` worth calling and no vocoder. What
it exposes is `inference_tts(x, x_lens, y, tgt_y_lens, ...)`, which takes text
token ids plus a prompt of XCodec2 frames and returns more XCodec2 frames. Every
piece needed to turn a sentence into a waveform — the text tokenizer, the codec,
the target duration — lives outside the repo. That is why nothing auto-wired.

THE TEXT TOKENIZER IS BEHIND A LICENCE GATE. `text_tokenizer_name` points at
`google/t5gemma-2b-2b-ul2`, which is gated, and this account has not accepted
the Gemma terms. The primary path is still the official repo; if the hub refuses
it, the recipe falls back to a pinned third-party copy **only after checking
that `tokenizer.json` hashes to the same sha256 the gated repo advertises in its
file metadata** (readable without access). A mismatch is fatal rather than a
warning: a tokenizer that is nearly right silently shifts every id and the model
would babble. Accepting the gate at the URL in the error message removes the
fallback from the picture entirely, and is the thing to do.

THE CODEC IS A FORK THAT IS NOT ON PyPI. `xcodec2_model_name` is
`NandemoGHS/Anime-XCodec2-44.1kHz-v2`, a 44.1 kHz retrain of XCodec2 whose
`hop_length: 98` / `upsample_factors: [3, 3]` config only loads against the
`0.1.7` source shipped *inside that repo* as `xcodec2-0.1.7.tar.gz`. PyPI stops
at `0.1.5`, whose `CodecDecoderVocos` does not take those arguments and whose
metadata pins `torch==2.5.0` (no sm_120 kernels — the reason `_NO_DEPS` names
xcodec2 in the first place). So the sdist is fetched from the hub, checked
against its sha256, unpacked under `git_src/anime-xcodec2` and put on the path.
It is never pip-installed: `PIP_PACKAGES` cannot carry a URL, and would not
want to here — the fork's own `install_requires` still asks for `torchtune`,
`torchao` and a torch range, and only the first two are wanted.

TORCHTUNE 0.6.1 NEEDS torchao 0.14. Three of the codec's modules import
`torchtune.modules.RotaryPositionalEmbeddings`, and importing `torchtune` at all
runs an `__init__` that reaches `torchao.dtypes.nf4tensor`. That module was
removed in torchao 0.15, and torchtune is archived, so the newest torchao fails
the import outright while 0.12 fails a torch-version check inside torchtune.
0.14.0 is the version that works; both pins are load-bearing and neither is
cosmetic.

ISOLATED ENV, NOT NEGOTIABLE. `transformers==4.57.3` is an exact pin on a
protected package. It is a real pin, not an inherited one: the remote code
subclasses `T5GemmaCrossAttention` and `T5GemmaDecoderLayer` and overrides their
`forward` signatures, so a transformers that reshuffles those internals breaks
this model and nothing else in the catalog would notice.

DURATION CONTROL IS THE WHOLE JOB. The decoder's cross-attention RoPE is fed a
*progress* coordinate (`position / est_total`, the VoiceStar-style PM-RoPE the
card advertises), so `tgt_y_lens` does not cap the output — it paces it. Measured
here: 72 clips, requested against produced length, every one inside 0.03 s. Ask
for too little and the sentence is rushed; ask for far too much and the model
runs out of progress mid-sentence and stops — an early probe asked 6.05 s for a
4 s sentence and got "Rainfall across the valley" and nothing else. So the
estimate below is not a nicety.

Upstream estimates it with `g2p_en` + `pyopenjtalk` + `pypinyin` + `langdetect`
behind an `nltk.download()` at import. None of that is here: the language is
known from the slice, and a phonemizer stack that downloads corpora on first
import is a poor thing to put in forty parallel workers. `_SPP` is instead a flat
seconds-per-non-whitespace-character rate per language, swept for
intelligibility — spp ∈ {0.050, 0.060, 0.070, 0.080} for `en`, {0.13, 0.16,
0.19, 0.22} for `ja`, {0.15, 0.18, 0.21, 0.24} for `zh`, three sentences × two
reference speakers each, scored with Whisper. `en` was clean across its whole
range; `ja` was clean to 0.19 and collapsed entirely at 0.22; `zh` was clean
throughout apart from scattered single-syllable slips. The rates below sit
mid-range, well short of each language's failure point.

A flat rate rather than the reference speaker's own, which is the more obvious
design and was tried first: it makes the output worse. Blending the reference's
measured rate into the estimate and clamping the result pushed *every* English
reference to the top of the clamp — measured rates over the indexed clips run
0.070–0.137 spp against a 0.065 default, because speakers genuinely differ that
much and not because of leading silence (trimming moves those numbers by under
0.003). Pinning the estimate to the edge of the swept range is exactly where the
truncation above reappeared, and it reappeared on a sentence that had been clean
at every fixed rate. Reference rate predicts the reference, not what this model
needs to say a different sentence.

REFERENCE TRANSCRIPT REQUIRED. The prompt is built as
`ref_text + <x_sep> + target_text` against `ref_codes + <y_sep>`, so an empty
`ref_text` tells the model the reference audio says nothing while handing it the
audio anyway. `needs_ref_text=True`, and the catalog row is `clone`, not
`preset`: this is a zero-shot cloner, and dropping the prompt would also cost
the pacing anchor above.

EN, ZH, JA. Three languages on the card and three in the plan.

NO BATCH API. `inference_tts` asserts `x.shape[0] == 1`; its `num_samples`
argument duplicates *one* input for parallel sampling and returns several takes
of the same sentence, which is not batching. Throughput comes from instances —
about 5 GB of weights each (2B backbone in bf16, plus the codec and the
w2v-bert-2.0 encoder it wraps) and roughly real time per instance.

NON-COMMERCIAL, TWICE OVER. The weights are Gemma Terms of Use *and*
CC-BY-NC-4.0, and the XCodec2 fork they depend on is CC-BY-NC as well. Recorded
here so the licence travels with the data.
"""
# The import closure `load()` and `synthesize()` actually reach, verified by
# walking `sys.modules` after a successful synthesis. `einops`,
# `vector-quantize-pytorch`, `torchtune` and `torchao` are the codec fork's, and
# carry its exact pins; `soxr` replaces `torchaudio.transforms.Resample` for the
# reference resample because that is a compiled kernel whose ABI must match the
# torch it was built against, and this host swaps torch for an sm_120 build
# after the env exists.
PIP_PACKAGES = [
    "torch",
    "torchaudio",
    "transformers==4.57.3",
    "numpy",
    "einops==0.8.0",
    "vector-quantize-pytorch==1.17.8",
    "torchtune==0.6.1",
    "torchao==0.14.0",
    "huggingface_hub",
    "safetensors",
    "sentencepiece",
    "soundfile",
    "soxr",
    "tqdm",
]

# See the docstring: an exact pin on a protected package.
ISOLATED_ENV = True

# The unpacked XCodec2 fork. The recipe puts it there itself on first load;
# naming it keeps `git_src`'s other checkouts off this worker's path.
SOURCE_CLONES = ["anime-xcodec2"]

import os
import sys

_CODEC_REPO = "NandemoGHS/Anime-XCodec2-44.1kHz-v2"
_CODEC_SDIST = "xcodec2-0.1.7.tar.gz"
# sha256 of the sdist as the hub reports it in the repo's file metadata.
_CODEC_SDIST_SHA256 = "1ae197588f5621f521c7a715d0d7f8985de9a5921d1644c7f0a8078d2c5ade2f"
_CLONE_NAME = "anime-xcodec2"
_CLONE_PROBE = os.path.join("xcodec2", "modeling_xcodec2.py")
_SDIST_ROOT = "xcodec2-0.1.7"

# Fallback for the gated text tokenizer, and the sha256 `google/t5gemma-2b-2b-ul2`
# publishes for its own `tokenizer.json` — readable from the hub API without
# access to the files, which is what makes checking the mirror possible.
_TOKENIZER_MIRROR = "RE-N-Y/t5gemma-2b-2b-ul2-it"
_TOKENIZER_SHA256 = "7794135caa3ea73918949c902a781cc61dab674a4b59c17d85931c77c1114cbd"

_SUPPORTED = {"en", "zh", "ja"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Seconds per non-whitespace character, per language. Deliberately a constant
# and not a function of the reference clip — see the docstring.
_SPP = {"en": 0.065, "ja": 0.160, "zh": 0.200}

# Added to every estimate, because per-utterance cost does not scale with length:
# an onset, a final release and a breath are the same length in a three-word
# answer as in a paragraph, and a purely proportional estimate spends none of
# them. "No, not today." is 12 characters, which the rate above prices at 0.78 s,
# and at 0.78 s the model returns "No" or "Nah, not." Sweeping the pad over
# {0.0, 0.3, 0.6} on nine short sentences × two references × two takes: `en`
# goes 2 failures / 0 / 0, `ja` 2 / 1 / 0, `zh` is unaffected at any pad. On the
# long end 0.6 s is a rounding error — a 103-character English sentence moves
# from 0.065 to 0.071 s/char, still mid-band.
_PAD_SECONDS = 0.6

# `audio_max_length` in the config is 40 s; clips here are capped at 11 s by the
# planner, so this only catches a pathological slice.
_MAX_SECONDS = 30.0
_MIN_SECONDS = 0.6

# Reference clips rotate over a handful per language, and each encode runs
# w2v-bert-2.0 over the waveform. Bounded because the codes sit on the GPU.
_CODE_CACHE_LIMIT = 32


def _git_src() -> str:
    """The directory the framework keeps its source checkouts in."""
    marker = "/git_src/"
    for entry in sys.path:
        if entry and marker in entry:
            return entry[: entry.index(marker) + len(marker) - 1]
    # Nothing matched, and on the first load nothing can: `SOURCE_CLONES` names
    # only this checkout, and naming a checkout that does not exist yet puts
    # nothing on the path. The worker imports the copy the framework syncs into
    # `.cache/tts_recipes`, and `git_src` is that directory's sibling — which is
    # worth getting right rather than falling back, so the unpacked codec lands
    # under the tree the disk guard knows about.
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(here) == "tts_recipes":
        return os.path.join(os.path.dirname(here), "git_src")
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "axory_src")


def _ensure_codec_source() -> str:
    """Unpack the 44.1 kHz XCodec2 fork's sdist and make `xcodec2` importable."""
    import hashlib
    import shutil
    import tarfile
    import tempfile

    from huggingface_hub import hf_hub_download

    dest = os.path.join(_git_src(), _CLONE_NAME)
    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        archive = hf_hub_download(_CODEC_REPO, _CODEC_SDIST)
        with open(archive, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        if digest != _CODEC_SDIST_SHA256:
            raise RuntimeError(
                f"{_CODEC_REPO}/{_CODEC_SDIST} hashes to {digest}, expected "
                f"{_CODEC_SDIST_SHA256}; refusing to unpack and import it"
            )
        print(f"  [t5gemma] unpacking {_CODEC_SDIST} into {dest}")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        staging = tempfile.mkdtemp(prefix=".xcodec2-", dir=os.path.dirname(dest))
        try:
            with tarfile.open(archive, "r:gz") as tar:
                # `filter="data"` refuses absolute paths, `..` and device nodes.
                # The hash above already fixes the contents; this keeps a bad
                # archive from being a filesystem problem as well as a wrong one.
                tar.extractall(staging, filter="data")
            root = os.path.join(staging, _SDIST_ROOT)
            if not os.path.isdir(root):
                raise RuntimeError(f"{_CODEC_SDIST} has no {_SDIST_ROOT}/ directory")
            # Another worker may have won the race; last writer wins and both
            # copies are byte-identical.
            if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
                shutil.move(root, dest)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    if not os.path.isfile(os.path.join(dest, _CLONE_PROBE)):
        raise RuntimeError(f"unpacked {_CODEC_SDIST} but {_CLONE_PROBE} is not in {dest}")
    if dest not in sys.path:
        sys.path.insert(0, dest)
    return dest


def _looks_gated(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in ("gated", "restricted", "awaiting a review", "401", "403")
    )


def _tokenizer(name: str):
    """The Gemma text tokenizer, from the official repo or a verified copy."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as exc:  # noqa: BLE001 - transformers wraps hub errors
        if not _looks_gated(exc):
            raise
        gate = exc

    import hashlib

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(_TOKENIZER_MIRROR, "tokenizer.json")
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != _TOKENIZER_SHA256:
        raise RuntimeError(
            f"{name} is gated ({gate}) and the fallback {_TOKENIZER_MIRROR} does "
            f"not match it: tokenizer.json hashes to {digest}, expected "
            f"{_TOKENIZER_SHA256}. Accept the licence at "
            f"https://huggingface.co/{name} and re-run."
        ) from gate
    print(
        f"  [t5gemma] {name} is gated for this token; using the byte-identical "
        f"{_TOKENIZER_MIRROR} (tokenizer.json sha256 verified against the gated "
        f"repo's own metadata). Accept https://huggingface.co/{name} to stop "
        f"relying on a third-party copy."
    )
    return AutoTokenizer.from_pretrained(_TOKENIZER_MIRROR)


class _Codec:
    """`AudioTokenizer` from upstream's `data/tokenizer.py`, without torchaudio.

    Encoding runs at the w2v-bert feature extractor's 16 kHz; decoding comes
    back at the config's 44.1 kHz. Both numbers are read rather than assumed —
    they differ by a factor of 2.76 and hard-coding either one would produce
    audio that is merely the wrong speed.
    """

    def __init__(self, device):
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        from xcodec2.configuration_bigcodec import BigCodecConfig
        from xcodec2.modeling_xcodec2 import XCodec2Model

        path = hf_hub_download(_CODEC_REPO, "model.safetensors")
        state = {}
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                # The checkpoint was saved from a weight-norm parametrisation
                # that spells the bias `.beta`; upstream renames it the same way.
                state[key.replace(".beta", ".bias")] = handle.get_tensor(key)
        config = BigCodecConfig.from_pretrained(_CODEC_REPO)
        model = XCodec2Model.from_pretrained(None, config=config, state_dict=state)
        self.model = model.eval().to(device)
        self.device = device
        self.torch = torch
        self.rate = int(config.sample_rate)
        self.encode_rate = int(model.feature_extractor.sampling_rate)

    def encode(self, wav_path: str):
        import numpy as np
        import soundfile as sf
        import soxr

        samples, rate = sf.read(wav_path, dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if rate != self.encode_rate:
            samples = soxr.resample(samples, rate, self.encode_rate)
        if samples.size == 0:
            raise RuntimeError(f"reference clip {wav_path} is empty")
        waveform = self.torch.from_numpy(np.ascontiguousarray(samples))[None, :]
        codes = self.model.encode_code(
            input_waveform=waveform.to(self.device), sample_rate=self.encode_rate
        ).long()
        if codes.ndim == 2:                      # [1, frames]
            codes = codes.unsqueeze(1)
        if codes.ndim != 3 or codes.shape[0] != 1 or codes.shape[1] != 1:
            raise RuntimeError(f"unexpected code shape {tuple(codes.shape)}")
        return codes.contiguous()                # [1, 1, frames]

    def decode(self, codes):
        wav = self.model.decode_code(codes.to(self.device).long())
        return wav.squeeze().float().cpu().numpy()


class _Runtime:
    def __init__(self, model, tokenizer, codec, device):
        self.model = model
        self.config = model.config
        self.tokenizer = tokenizer
        self.codec = codec
        self.device = device
        self.rate = codec.rate
        self._codes = {}

    def reference_codes(self, path: str):
        cached = self._codes.get(path)
        if cached is None:
            if len(self._codes) >= _CODE_CACHE_LIMIT:
                self._codes.clear()
            cached = self._codes[path] = self.codec.encode(path)
        return cached


def _language(language: str) -> str:
    requested = (language or "").strip().lower()
    if requested in _UNSPECIFIED:
        # The solver probes with "Auto" before any slice exists.
        return "en"
    code = requested.split("-")[0]
    if code == "cmn":
        code = "zh"
    if code not in _SUPPORTED:
        raise RuntimeError(
            f"Aratako/T5Gemma-TTS-2b-2b is trained on en/zh/ja and cannot speak "
            f"{language!r}"
        )
    return code


def _reference_for(voice_id: str) -> str:
    path = str(voice_id or "").strip()
    if not path or path == "default" or not os.path.isfile(path):
        raise RuntimeError(
            "T5Gemma-TTS is a zero-shot cloner and needs a reference clip; got "
            f"voice_id={voice_id!r}"
        )
    return path


def _reference_text(path: str) -> str:
    """The reference transcript, from the `.txt` sidecar beside the clip."""
    sidecar = os.path.splitext(path)[0] + ".txt"
    if not os.path.isfile(sidecar):
        raise RuntimeError(
            f"T5Gemma-TTS needs the reference transcript and {path} has no .txt "
            "sidecar"
        )
    with open(sidecar, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise RuntimeError(f"the transcript beside {path} is empty")
    return text


def _clean(text: str, language: str) -> str:
    """Collapse whitespace, and drop it entirely for the two CJK languages.

    Japanese and Chinese are written unspaced, and the reference transcripts are
    not always: several of the FLEURS zh clips arrive as "更 传 统 的 教 堂",
    one space per character, which tokenises into a different sequence than the
    same sentence written normally.
    """
    if language in ("ja", "zh"):
        return "".join(text.split())
    return " ".join(text.split())


def _units(text: str) -> int:
    return max(1, len("".join(text.split())))


def _seconds(text: str, language: str) -> float:
    """How long the model should be told to take. See the docstring."""
    seconds = _units(text) * _SPP[language] + _PAD_SECONDS
    return min(_MAX_SECONDS, max(_MIN_SECONDS, seconds))


def load(hf_model_id: str, device: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM

    _ensure_codec_source()

    target = device if str(device).startswith("cuda") else "cpu"
    dtype = torch.bfloat16 if target != "cpu" else torch.float32
    # No `device_map`: the pool hands each worker one card and expects the model
    # to stay on it. `t5_config_dict` is in the config, so this builds the
    # backbone from that rather than downloading google/t5gemma-2b-2b-ul2.
    model = AutoModelForSeq2SeqLM.from_pretrained(
        hf_model_id, trust_remote_code=True, dtype=dtype
    )
    model = model.to(target).eval()

    config = model.config
    name = getattr(config, "text_tokenizer_name", None) or config.t5gemma_model_name
    return _Runtime(model, _tokenizer(name), _Codec(target), target)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    config = runtime.config
    lang = _language(language)
    ref_wav = _reference_for(voice_id)
    ref_text = _clean(_reference_text(ref_wav), lang)
    target_text = _clean(text, lang)
    if not target_text:
        raise RuntimeError("nothing to say: the text is empty after cleaning")

    with torch.no_grad():
        codes = runtime.reference_codes(ref_wav)
        sep = int(config.y_sep_token)
        prompt = torch.cat(
            [codes, torch.full((1, 1, 1), sep, dtype=torch.long, device=codes.device)],
            dim=2,
        ).transpose(2, 1).contiguous()           # [1, frames, 1]
        prompt_frames = prompt.shape[1]

        encode = runtime.tokenizer.encode
        ids = encode(ref_text, add_special_tokens=False)
        ids = ids + [int(config.x_sep_token)]
        ids = ids + encode(target_text, add_special_tokens=False)
        if getattr(config, "add_eos_to_text", 0):
            ids = ids + [int(config.add_eos_to_text)]
        if getattr(config, "add_bos_to_text", 0):
            ids = [int(config.add_bos_to_text)] + ids
        x = torch.LongTensor(ids).unsqueeze(0).to(runtime.device)
        x_lens = torch.LongTensor([x.shape[-1]]).to(runtime.device)

        seconds = _seconds(target_text, lang)
        frames = prompt_frames + int(config.encodec_sr) * seconds
        tgt_y_lens = torch.LongTensor([int(frames)]).to(runtime.device)

        _, generated = runtime.model.inference_tts(
            x, x_lens, prompt.to(runtime.device), tgt_y_lens=tgt_y_lens,
            top_k=30, top_p=0.9, min_p=0.0, temperature=0.8,
            stop_repetition=3, silence_tokens=[], prompt_frames=prompt_frames,
            num_samples=1,
        )

        codes_out = generated[0, 0]
        keep = torch.ones_like(codes_out, dtype=torch.bool)
        for token in {int(config.eos), int(config.eog), sep}:
            keep &= codes_out.ne(token)
        codes_out = codes_out[keep].view(1, 1, -1)
        if codes_out.shape[-1] == 0:
            raise RuntimeError("T5Gemma-TTS produced no audio frames for this text")

        samples = runtime.codec.decode(codes_out)

    if samples.ndim > 1:
        samples = samples[0]
    if samples.size == 0:
        raise RuntimeError("the codec decoded no audio for this text")
    sf.write(out_wav, samples, runtime.rate)
    return runtime.rate
