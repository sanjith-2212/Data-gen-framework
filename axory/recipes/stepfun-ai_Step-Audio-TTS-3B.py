"""Step-Audio-TTS-3B — hand-written recipe. 18.2 hours, Chinese, English, Japanese.

Same shape as the Step-Audio-EditX recipe next door, and for the same reason:
the upstream project is a *script directory*, not a library. `tts.py`,
`tokenizer.py`, `utils.py`, `cosyvoice/` and `funasr_detach/` sit at the
repository root and import each other by bare name, so the only way to use it is
to put that root on `sys.path`. A root that donates `tts`, `tokenizer` and
`utils` as top-level modules would poison every other recipe sharing the
worker's path, which is why the checkout lives under `.cache/model_src/` and
`SOURCE_CLONES` is empty. (This clone used to sit in `git_src`, where
`source_clone_dirs()` handed it to everybody; it was moved when this recipe was
written.)

Where this differs from EditX is the language model. `StepAudioTTS.__init__`
builds the LLM with `AutoModelForCausalLM.from_pretrained(...,
trust_remote_code=True)`, and the checkpoint's `modeling_step1.py` is not usable
here:

  * Its fast path is `torch.ops.Optimus.fwd`, provided by three prebuilt `.so`
    files in the checkpoint's `lib/` — cp310 extensions linked against torch
    2.2, 2.3 and 2.5. This environment is Python 3.12 on torch 2.9-and-up, so
    none of them load. `load_optimus_ths_lib` swallows the failure and prints
    "flash attn is disabled", which is why the breakage is quiet.
  * The fallback is a bare `except:` around SDPA that rebuilds the full ALiBi
    bias every layer of every step: `build_alibi_cache` materialises an
    `(n_heads, L, L)` fp32 tensor before slicing one row out of it. At 48 heads
    and a 4k context that is 3 GB — per layer, per token. It is correct and
    completely unusable.

So the LLM runs on vLLM instead, exactly as EditX's own upstream code chose to:
vLLM 0.27.1 ships `Step1ForCausalLM`, which is this checkpoint's
`architectures` entry, and its attention implements the ALiBi-with-sqrt bias
natively. `_Sampler` below stands in for the object
`AutoModelForCausalLM.from_pretrained` would have returned — it exposes the one
method `StepAudioTTS.__call__` uses, `generate`, and returns the same
prompt-plus-completion-plus-EOS tensor that `HF`'s does, so upstream's slicing
(`output_ids[:, len(token_ids):-1]`) keeps working untouched. Everything else —
the prompt template, the reference-clip preprocessing, the CosyVoice call — is
upstream's code, unmodified.

EXPECTED YIELD. This model is unusually sensitive to the reference clip, and
our references are Common Voice recordings. Given a clean studio prompt — the
upstream demo's own `Tingting_prompt.wav` — it reads English and Chinese
correctly and stops when it should. Given an amateur one it reads the sentence
correctly and then *keeps going*, saying the word "assistant" over and over
until it runs out of budget. Measured over 30 English sentences against three
Common Voice references, about half overrun; Chinese was clean in every test.
Things that were tried and did not help: sampling temperature (0.7 as upstream
sets it is as good as anything, and 0.1 is worse — the low-temperature runs
latch into the loop more readily, not less), and reference bandwidth (the
upstream clip downsampled to our references' 16 kHz still behaves). What did
help was trimming the silence off the references, which is now done for every
model in `axory.refspeakers.trim_silence` — before it, the overruns were long
holes of silence rather than surplus speech, and the worst case was 24 s of
audio for a 17-word sentence.

The overrunning clips are caught by `axory.audio.validate`'s duration-against-
transcript check and land in `_rejected/`, so they cost GPU time rather than
corpus quality. `_token_budget` scales the generation cap to the text so that
each one costs about a third of what the flat 36-second cap allowed.

Three details that are easy to get wrong:

  * `tie_word_embeddings` is absent from this repo's `config.json` (EditX's has
    it, set to false). `PretrainedConfig` defaults it to **True**, and vLLM's
    `Step1ForCausalLM` reads it with `getattr(config, "tie_word_embeddings",
    True)` — so the untied `lm_head.weight` the checkpoint really ships would be
    loaded straight over `embed_tokens`. That is a silent wrong-weights bug, not
    a crash, so `hf_overrides` pins it false.
  * Upstream's `RepetitionAwareLogitsProcessor` is a transformers
    `LogitsProcessor` and means nothing to vLLM. It is reimplemented as a vLLM
    per-request processor below; without it the audio-token stream latches into
    a loop and the clip ends in a held vowel.
  * `register_speakers()` opens `"speakers/speakers_info.json"` *relative to the
    process cwd* and then runs the full reference-preprocessing pipeline over
    three preset prompts. This recipe clones from a supplied reference clip and
    never uses a preset, so the method is replaced with one that sets an empty
    dict — which also removes a cwd dependency the worker cannot honour.

The unused `CosyVoice-300M-25Hz-Music` vocoder — a second gigabyte of weights
that only the `(RAP)` and `(哼唱)` prompt tags reach — is neither downloaded nor
constructed, and `synthesize` refuses text carrying those tags rather than
dereferencing the `None` that stands in for it.

Cloning-only, and the reference clip's transcript is required: the prompt
template has a slot for it and an empty one produces mumbling. `axory.refspeakers`
leaves the transcript in a `.txt` sidecar; without one the pair is skipped.

Global variables:
    PIP_PACKAGES: what the isolated environment needs.
    ISOLATED_ENV: True — vLLM and onnxruntime-gpu do not belong in the shared venv.
    PYTHON_VERSION: "3.12", matching the EditX environment vLLM 0.27.1 was proven on.
    SOURCE_CLONES: empty; the checkout is this recipe's own, under `model_src`.
"""
from __future__ import annotations

PIP_PACKAGES = [
    # Pinned to the version proven to run on this host's sm_120 cards, and the
    # one whose registry was checked for `Step1ForCausalLM`. vLLM brings its own
    # torch, so torch is not listed separately: letting both float invites a
    # resolver backtrack that ends on a CPU-only wheel.
    "vllm==0.27.1",
    "torchaudio",
    "numpy",
    "librosa",
    "soundfile",
    "scipy",
    # `StepAudioTokenizer` and `CosyVoiceFrontEnd` both run ONNX graphs on
    # CUDAExecutionProvider; the CPU wheel would silently fall back and become
    # the slowest step in the clip.
    "onnxruntime-gpu",
    # `tokenizer.py` and `cosyvoice/cli/frontend.py` both do a bare
    # `import whisper` for the log-mel front end.
    "openai-whisper",
    # The vendored CosyVoice vocoder: HyperPyYAML config, conformer encoder,
    # diffusers-based flow matching.
    "hyperpyyaml",
    "omegaconf",
    "conformer==0.3.2",
    "diffusers",
    "einops",
    "sentencepiece",
    # `utils.py` imports `sox` at module scope even though only the streaming
    # paths resample through it. The CLI it shells out to is on the host.
    "sox",
    # funasr_detach's paraformer path: feature extraction, its YAML config
    # loader, and the text side of the ASR tables. Its `__init__` imports every
    # submodule inside a bare `except`, so a missing dependency is silent until
    # the model class it registers turns out to be the one you needed; this is
    # the set that leaves paraformer-online registered.
    "kaldiio",
    "torch-complex",
    "editdistance",
    "humanfriendly",
    "hydra-core",
    "jieba",
    "pypinyin",
    "tensorboardX",
    "protobuf",
    "six",
    "tqdm",
    # FlashInfer shells out to `ninja` for its JIT kernels. The sampler that
    # triggered it is switched off in `load()`, but vLLM has other JIT paths and
    # a missing build tool surfaces as an opaque "Engine core initialization
    # failed", so the 300 kB wheel stays.
    "ninja",
    "huggingface-hub",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES: list[str] = []

import hashlib
import os
import subprocess
import sys
import threading
import types

_REPO_URL = "https://github.com/stepfun-ai/Step-Audio.git"
_CLONE_NAME = "Step-Audio"
# Present in the repository root and nowhere else, so finding it means the
# checkout is complete rather than a half-finished clone.
_MARKER = "tts.py"
# Top-level names this checkout would otherwise donate to every importer.
_SHADOWED = (
    "tts", "tokenizer", "utils", "cosyvoice", "funasr_detach", "stepaudio",
    "app", "tts_app", "tts_inference", "offline_inference", "call_vllm_chat",
    "speakers", "examples", "assets",
)

_MODEL_REPO = "stepfun-ai/Step-Audio-TTS-3B"
_TOKENIZER_REPO = "stepfun-ai/Step-Audio-Tokenizer"
# Enough of each snapshot to fail early and loudly if a download was truncated.
_MODEL_REQUIRED = (
    "config.json",
    "configuration_step1.py",
    "model.safetensors.index.json",
    "tokenizer.model",
    "CosyVoice-300M-25Hz/cosyvoice.yaml",
    "CosyVoice-300M-25Hz/flow.pt",
    "CosyVoice-300M-25Hz/hift.pt",
    "CosyVoice-300M-25Hz/campplus.onnx",
    "CosyVoice-300M-25Hz/speech_tokenizer_v1.onnx",
)
_TOKENIZER_REQUIRED = ("linguistic_tokenizer.npy", "speech_tokenizer_v1.onnx")
# `lib/` is 94 MB of unloadable cp310 extensions and the Music vocoder is a
# gigabyte for a code path this recipe refuses to take. See the module docstring.
_MODEL_IGNORED = ["lib/*", "CosyVoice-300M-25Hz-Music/*", "*.md", "assets/*"]

# The CosyVoice-300M-25Hz vocoder's own `sample_rate`, and what
# `StepAudioTTS.__call__` returns alongside the waveform.
_SAMPLE_RATE = 22050
_LANGUAGES = {"zh", "en", "ja"}
_MAX_MODEL_LEN = 8192
# The flow model runs at 41.667 tokens/s (five interleaved codes per 120 ms), so
# this is roughly 36 seconds — three times the pipeline's longest clip, and a
# bound on how much wall-clock one runaway generation can burn.
_MAX_NEW_TOKENS = 1500
# Audio tokens per second, from `cosyvoice.yaml`'s `input_frame_rate`. Used to
# turn "how long should this sentence take to say" into a token budget.
_TOKENS_PER_SECOND = 41.667
# How far past the expected duration a generation may run before it is cut off.
# This model does not reliably stop when the reference prompt is an amateur
# recording: it reads the sentence correctly and then keeps going, saying the
# word "assistant" until it hits the cap. Those clips are rejected downstream
# whatever happens, so the only question is how much GPU time each one costs —
# 36 seconds at the flat cap, or about a third of that with the budget scaled to
# the text. The multiplier is deliberately looser than the validator's, so the
# cap never turns a clip the validator would have accepted into a truncated one.
_LENGTH_BUDGET_FACTOR = 2.5
_LENGTH_BUDGET_FLOOR_TOKENS = 120
# Upstream passes neither, so `generate` picks up transformers' defaults.
_TOP_K = 50
_TOP_P = 1.0
_TEMPERATURE = 0.7
# `config.json`; also the id upstream strips off the end of the completion.
_EOS_TOKEN_ID = 3
_DEFAULT_GPU_FRACTION = 0.30
# Ceiling for `synthesize_batch`, and the engine's `max_num_seqs`. Held to 16
# rather than the ladder's 32 because this engine is given 30% of a card and
# every one of those sequences may run to `_MAX_NEW_TOKENS`; the KV pool is what
# would run out, and vLLM answers that by preempting and recomputing, which is
# slower than the smaller batch would have been.
MAX_BATCH = 16
# `RepetitionAwareLogitsProcessor`'s constants, kept as upstream wrote them.
_REPETITION_WINDOW = 10
_REPETITION_THRESHOLD = 0.1
# `(RAP)` and `(哼唱)` route to the Music vocoder, which this recipe does not load.
_MUSIC_TAGS = ("RAP", "哼唱")
# Reference clips repeat across a run; their preprocessing is three model
# invocations. Bounded so a long run cannot accumulate every speaker it saw.
_PROMPT_CACHE_LIMIT = 32

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}

# Serialises the one-time `sys.path` mutation and the imports that depend on it.
_IMPORT_LOCK = threading.Lock()

_LOGITS_PROCESSOR = None


def _clone_parent() -> str:
    """`.cache/model_src`, beside the solver's own caches but not on its path."""
    here = os.path.dirname(os.path.abspath(__file__))
    # The recipe runs from `.cache/tts_recipes/`, so the repository root is two
    # levels up; when it runs from the curated source tree it is `axory/recipes`,
    # which is also two levels up. Both land in the same place.
    root = os.path.dirname(os.path.dirname(here))
    return os.path.join(root, ".cache", "model_src")


def _source_root() -> str:
    target = os.path.join(_clone_parent(), _CLONE_NAME)
    if os.path.isfile(os.path.join(target, _MARKER)):
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", _REPO_URL, target],
        check=True, capture_output=True, text=True,
    )
    if not os.path.isfile(os.path.join(target, _MARKER)):
        raise RuntimeError(f"cloned {_REPO_URL} but {_MARKER} is missing")
    return target


def _prime_path(root: str) -> None:
    if root in sys.path:
        return
    for name in _SHADOWED:
        existing = sys.modules.get(name)
        if existing is not None:
            origin = getattr(existing, "__file__", "") or ""
            if not origin.startswith(root):
                # Another clone already owns the name. Dropping it is safe here
                # because nothing on this path has used it yet, and leaving it
                # would give `tts.py` somebody else's `utils`.
                del sys.modules[name]
    sys.path.insert(0, root)


def _snapshot(repo: str, required: tuple[str, ...],
              ignored: list[str] | None = None) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo, token=os.environ.get("HF_TOKEN") or None,
        ignore_patterns=ignored if ignored is not None else ["*.md", "assets/*"],
    )
    missing = [name for name in required if not os.path.exists(os.path.join(path, name))]
    if missing:
        raise RuntimeError(f"{repo} snapshot is missing {', '.join(missing)}")
    return path


def _stub_funasr() -> None:
    """Satisfy a dead `import funasr` in the vendored ASR fork.

    `funasr_detach` is upstream's detached copy of FunASR, vendored precisely so
    that the real package is not a dependency — and then `register.py` ends with
    a bare `import funasr`, directly below a commented-out import, that nothing
    in the tree uses. Installing the real FunASR to satisfy one dead line would
    drag a second torch/torchaudio/librosa dependency set into an environment
    already holding vLLM 0.27.1, so an empty module is registered instead.
    """
    if "funasr" not in sys.modules:
        sys.modules["funasr"] = types.ModuleType("funasr")


def _ban_recent_repeat(output_ids, logits):
    """Upstream's `RepetitionAwareLogitsProcessor`, one request at a time.

    The original bans the most recent token whenever it makes up more than a
    tenth of a ten-token window — that is, whenever it has already appeared once
    before in those ten. Its window covers prompt-plus-completion because
    transformers hands the processor the whole `input_ids`; here it covers the
    completion only, so the rule starts biting ten tokens in instead of
    immediately. The first ten steps of an utterance are its onset and do not
    loop, so the difference is not audible.
    """
    if len(output_ids) < _REPETITION_WINDOW:
        return logits
    window = output_ids[-_REPETITION_WINDOW:]
    last = window[-1]
    if window.count(last) / _REPETITION_WINDOW > _REPETITION_THRESHOLD:
        logits[last] = float("-inf")
    return logits


def _repetition_logits_processor():
    """The vLLM wrapper class, built on first use.

    vLLM is imported inside the function rather than at module scope because
    this file is also read — and its directives parsed — outside the isolated
    environment, where vLLM does not exist.
    """
    global _LOGITS_PROCESSOR
    if _LOGITS_PROCESSOR is None:
        from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

        class _RepetitionAware(AdapterLogitsProcessor):
            def is_argmax_invariant(self) -> bool:
                return False

            def new_req_logits_processor(self, params):
                del params  # applies to every request this engine serves
                return _ban_recent_repeat

        _LOGITS_PROCESSOR = _RepetitionAware
    return _LOGITS_PROCESSOR


class _Sampler:
    """The `AutoModelForCausalLM` stand-in handed to `StepAudioTTS`.

    `generate` is what `StepAudioTTS.__call__` calls, and only with the keyword
    set it uses. `seed` and `token_budget` are written by `synthesize` before
    each call — the seed so that a given text always produces the same clip, the
    budget because `StepAudioTTS.__call__` does not pass the text down and there
    is no other way to make the cap depend on it.

    `generate_many` is not part of that contract: `synthesize_batch` calls it
    directly, having done by hand what `__call__` does around the LM. It exists
    because the whole point of batching here is to hand vLLM more than one
    sequence at a time, and `__call__` structurally cannot.
    """

    def __init__(self, engine):
        self.engine = engine
        self.seed = 0
        self.token_budget = _MAX_NEW_TOKENS

    def _params(self, seed: int, budget: int, prompt_len: int):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=_TEMPERATURE,
            top_k=_TOP_K,
            top_p=_TOP_P,
            max_tokens=min(self.token_budget if budget is None else budget,
                           _MAX_NEW_TOKENS,
                           max(1, _MAX_MODEL_LEN - prompt_len)),
            seed=seed,
            stop_token_ids=[_EOS_TOKEN_ID],
            # Nothing reads the text: the completion is audio codes.
            detokenize=False,
        )

    def generate_many(self, prompts, seeds, budgets) -> list:
        """N prompts in one engine call -> N lists of produced token ids.

        Per-request `SamplingParams`, so each clip keeps the seed derived from
        its own text and the token cap derived from its own length. Batching
        therefore does not change what any individual clip sounds like, which is
        not true of the models whose sampler is process-global.

        Returns the generated ids only — no prompt echo and no trailing EOS,
        unlike `generate`, whose caller expects both because it is impersonating
        transformers.
        """
        from vllm.inputs import TokensPrompt

        requests = [TokensPrompt(prompt_token_ids=[int(t) for t in prompt])
                    for prompt in prompts]
        params = [self._params(seed, budget, len(prompt))
                  for seed, budget, prompt in zip(seeds, budgets, prompts)]
        outputs = self.engine.generate(requests, params, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError(
                f"Step-Audio-TTS returned {len(outputs)} completions for "
                f"{len(requests)} prompts"
            )

        produced = []
        for output in outputs:
            tokens = ([int(token) for token in output.outputs[0].token_ids]
                      if output.outputs else [])
            while tokens and tokens[-1] == _EOS_TOKEN_ID:
                tokens.pop()
            produced.append(tokens)
        return produced

    def generate(self, input_ids, max_length=_MAX_MODEL_LEN,
                 temperature=_TEMPERATURE, do_sample=True,
                 logits_processor=None, **_ignored):
        import torch
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        # The repetition rule is an engine-level processor here, so upstream's
        # transformers one is accepted and dropped rather than silently ignored
        # at a distance.
        del logits_processor

        prompt = [int(token) for token in input_ids[0].tolist()]
        budget = min(self.token_budget, _MAX_NEW_TOKENS,
                     max(1, max_length - len(prompt)))
        params = SamplingParams(
            temperature=float(temperature) if do_sample else 0.0,
            top_k=_TOP_K if do_sample else -1,
            top_p=_TOP_P,
            max_tokens=budget,
            seed=self.seed,
            stop_token_ids=[_EOS_TOKEN_ID],
            # Nothing reads the text: the completion is audio codes, and the
            # caller subtracts 65536 from the ids and hands them to a vocoder.
            detokenize=False,
        )
        outputs = self.engine.generate(
            [TokensPrompt(prompt_token_ids=prompt)], params, use_tqdm=False
        )
        produced = [int(token) for token in outputs[0].outputs[0].token_ids]
        while produced and produced[-1] == _EOS_TOKEN_ID:
            produced.pop()
        if not produced:
            raise RuntimeError("Step-Audio-TTS produced no audio tokens")
        # `__call__` slices `[:, len(token_ids):-1]`, i.e. it expects the prompt
        # back at the front and one token to discard at the end. vLLM returns
        # neither, so both are restored.
        return torch.tensor([prompt + produced + [_EOS_TOKEN_ID]], dtype=torch.long)


def _no_preset_speakers(self) -> None:
    """Replacement for `register_speakers`; see the module docstring."""
    self.speakers_info = {}


def _memoise_prompt_wav(cls) -> None:
    """Cache `preprocess_prompt_wav` on the reference clip's identity.

    One call is a funasr encoder pass, an ONNX speech-tokenizer pass and a
    campplus embedding — comfortably more work than generating a five-second
    clip. A run reuses the same handful of reference speakers for thousands of
    utterances, and nothing downstream mutates the returned tensors: `__call__`
    only ever casts them, which copies.
    """
    original = cls.preprocess_prompt_wav
    if getattr(original, "_axory_memoised", False):
        return

    def _cached(self, prompt_wav_path: str):
        cache = self.__dict__.setdefault("_axory_prompt_cache", {})
        try:
            stat = os.stat(prompt_wav_path)
            key = (os.path.abspath(prompt_wav_path), stat.st_mtime_ns, stat.st_size)
        except OSError:
            return original(self, prompt_wav_path)
        if key not in cache:
            if len(cache) >= _PROMPT_CACHE_LIMIT:
                cache.pop(next(iter(cache)))
            cache[key] = original(self, prompt_wav_path)
        return cache[key]

    _cached._axory_memoised = True
    cls.preprocess_prompt_wav = _cached


def _patch_tts_module(step_tts, sampler) -> None:
    """Swap the transformers LLM for vLLM and drop the paths we do not use."""
    if getattr(step_tts, "_axory_patched", False):
        return

    # Loads three cp310 `.so` files that cannot bind to this torch, catches its
    # own failure and prints about it. The files are not even downloaded here.
    step_tts.load_optimus_ths_lib = lambda *args, **kwargs: False

    class _AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            del args, kwargs
            return sampler

    step_tts.AutoModelForCausalLM = _AutoModelForCausalLM

    original_tokenizer = step_tts.AutoTokenizer

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            # `tokenizer_config.json` does not mention `add_bos_token`, and the
            # default moved: transformers 4.x said True, transformers 5 says
            # False. `StepAudioTTS.tokenize` encodes each role header
            # separately — "system\n", "human\n", "assistant\n" — so the flag
            # decides whether every turn of the prompt opens with token 1, and
            # the checkpoint was released against the 4.x behaviour. Without it
            # the model still speaks, but it loses track of how much is left to
            # say: "Hello there." ran to the token cap and produced thirty-six
            # seconds of babble. Restored explicitly rather than by pinning
            # transformers, which vLLM 0.27.1 also has an opinion about.
            kwargs.setdefault("add_bos_token", True)
            return original_tokenizer.from_pretrained(*args, **kwargs)

    step_tts.AutoTokenizer = _AutoTokenizer

    original_cosy = step_tts.CosyVoice

    def _cosy_voice(model_dir):
        if os.path.basename(str(model_dir).rstrip("/")).endswith("-Music"):
            return None
        return original_cosy(model_dir)

    step_tts.CosyVoice = _cosy_voice
    step_tts.StepAudioTTS.register_speakers = _no_preset_speakers
    _memoise_prompt_wav(step_tts.StepAudioTTS)
    step_tts._axory_patched = True


class _Runtime:
    def __init__(self, engine, sampler, device: str):
        self.engine = engine
        self.sampler = sampler
        self.device = device
        self.lock = threading.Lock()


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False
    del hf_model_id  # one checkpoint; the ids are fixed above

    root = _source_root()
    model_path = _snapshot(_MODEL_REPO, _MODEL_REQUIRED, _MODEL_IGNORED)
    tokenizer_path = _snapshot(_TOKENIZER_REPO, _TOKENIZER_REQUIRED)

    # vLLM picks its GPU from CUDA_VISIBLE_DEVICES, not from a device string;
    # the worker process already owns one card, so pin it before the engine
    # exists rather than trying to move it afterwards. The vendored CosyVoice
    # hard-codes `torch.device("cuda")`, which then resolves to the same card.
    index = str(device).split(":")[-1] if str(device).startswith("cuda") else ""
    if index.isdigit():
        os.environ["CUDA_VISIBLE_DEVICES"] = index
    # Step1 uses ALiBi-with-sqrt positional bias, which only the Triton backend
    # implements; on FlashAttention the engine core dies with "use_alibi_sqrt is
    # not supported by backend FLASH_ATTN". vLLM 0.27 no longer reads
    # VLLM_ATTENTION_BACKEND — it logs "Unknown vLLM environment variable
    # detected" and picks FLASH_ATTN anyway — so the engine argument below is
    # what actually decides. The variable is still set for anything inside vLLM
    # that consults it directly.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    # vLLM's default sampler path JIT-compiles a FlashInfer top-k/top-p kernel
    # on the first token, which needs `ninja` and several minutes of nvcc. At
    # this engine's batch sizes the native PyTorch sampler is not measurably
    # slower, and a fleet of instances racing to populate `~/.cache/flashinfer`
    # is a startup hazard rather than an optimisation.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # Run the engine core in this process instead of a child. Two reasons: the
    # custom logits processor is passed as a class object and a spawned core
    # would have to import it from a module that `runpy.run_path` never created;
    # and an engine core in its own process outlives a killed worker — one was
    # found holding 30 GB on an idle card for forty minutes.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    fraction = float(os.environ.get("AXORY_STEPAUDIO_GPU_FRAC", _DEFAULT_GPU_FRACTION))

    # Built before `sys.path` is primed, so that vLLM's own import graph cannot
    # pick up `utils` or `tokenizer` from the checkout.
    from vllm import LLM

    engine = LLM(
        model=model_path,
        tokenizer=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=fraction,
        max_model_len=_MAX_MODEL_LEN,
        enforce_eager=True,
        # `synthesize_batch` submits up to `MAX_BATCH` requests at once and the
        # scheduler will only run as many per step as this allows; leaving it at
        # 1 would queue the batch and make it a slow loop with extra bookkeeping.
        max_num_seqs=MAX_BATCH,
        attention_backend="TRITON_ATTN",
        # See the module docstring: absent from this repo's config, defaulted to
        # True by `PretrainedConfig`, and the checkpoint ships an untied head.
        hf_overrides={"tie_word_embeddings": False},
        logits_processors=[_repetition_logits_processor()],
        seed=0,
    )
    sampler = _Sampler(engine)

    with _IMPORT_LOCK:
        _prime_path(root)
        _stub_funasr()
        from tokenizer import StepAudioTokenizer
        import tts as step_tts

        _patch_tts_module(step_tts, sampler)
        audio_tokenizer = StepAudioTokenizer(tokenizer_path)
        speaker = step_tts.StepAudioTTS(model_path, audio_tokenizer)
    return _Runtime(speaker, sampler, str(device))


def _token_budget(text: str) -> int:
    """How many audio tokens `text` should need, with room to spare.

    A local copy of the pipeline's speaking-rate estimate — 150 words a minute,
    or 4.5 characters a second for the character-timed scripts — because this
    file runs in an isolated virtualenv where `axory.audio` is not importable.
    Kept loose on purpose: the point is to stop a runaway, not to trim a clip
    the validator would have accepted.
    """
    def is_cjk(char: str) -> bool:
        point = ord(char)
        return 0x3040 <= point <= 0x9FFF or 0xAC00 <= point <= 0xD7AF

    cjk = sum(1 for ch in text if is_cjk(ch))
    # A run of Chinese has no spaces in it, so it would otherwise be counted
    # once as a word on top of being counted per character.
    words = sum(
        1 for word in text.split()
        if any(ch.isalnum() for ch in word) and not any(is_cjk(ch) for ch in word)
    )
    seconds = cjk * 0.22 + words * 0.40
    tokens = int(seconds * _LENGTH_BUDGET_FACTOR * _TOKENS_PER_SECOND)
    return max(_LENGTH_BUDGET_FLOOR_TOKENS, min(_MAX_NEW_TOKENS, tokens))


def _check_request(runtime, text: str, voice_id: str, language: str) -> str:
    """Validate one request and return the reference clip's transcript.

    Raises for anything this recipe declines to speak, which is the same set of
    reasons the single-clip path has always raised for.
    """
    requested = (language or "").strip().lower()
    code = "zh" if requested in _UNSPECIFIED else requested.split("_")[0][:2]
    if code not in _LANGUAGES:
        raise RuntimeError(
            f"Step-Audio-TTS-3B speaks {', '.join(sorted(_LANGUAGES))}, not {code!r}"
        )

    reference = str(voice_id or "")
    if not reference or reference in _UNSPECIFIED or not os.path.isfile(reference):
        raise RuntimeError(
            "Step-Audio-TTS-3B is used here as a cloning model and was given no "
            f"reference clip (voice_id={voice_id!r})"
        )
    sidecar = os.path.splitext(reference)[0] + ".txt"
    prompt_text = ""
    if os.path.isfile(sidecar):
        with open(sidecar, "r", encoding="utf-8") as handle:
            prompt_text = handle.read().strip()
    if not prompt_text:
        raise RuntimeError(
            f"no transcript beside {os.path.basename(reference)}; the clone "
            "prompt template has a slot for the reference text and an empty one "
            "produces mumbling, so this pair is skipped rather than recorded"
        )

    if runtime.engine.detect_instruction_name(text) in _MUSIC_TAGS:
        raise RuntimeError(
            "text opens with a RAP or humming tag, which routes to the "
            "CosyVoice-300M-25Hz-Music vocoder this recipe does not load"
        )
    return prompt_text


def _seed_for(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) % (2 ** 31 - 1)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    import soundfile as sf
    import torch

    prompt_text = _check_request(runtime, text, voice_id, language)
    reference = str(voice_id)
    seed = _seed_for(text)
    torch.manual_seed(seed)

    with runtime.lock:
        runtime.sampler.seed = seed
        runtime.sampler.token_budget = _token_budget(text)
        audio, rate = runtime.engine(
            text,
            "clone",
            {"wav_path": reference, "speaker": "clone", "prompt_text": prompt_text},
        )

    samples = audio.detach().to(torch.float32).cpu().numpy()
    if samples.ndim > 1:
        samples = samples.squeeze()
    if samples.size == 0:
        raise RuntimeError("Step-Audio-TTS-3B returned an empty waveform")
    sf.write(out_wav, samples, int(rate or _SAMPLE_RATE))
    return int(rate or _SAMPLE_RATE)


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    """`StepAudioTTS.__call__`, unrolled so the LM step can take the whole batch.

    Upstream's `__call__` is prompt-build, one `generate`, one vocoder pass, and
    it is structurally single-text: it takes a `str`. Rather than call it N
    times, the three stages are run separately here — the prompt build and the
    vocoder stay per clip (both are cheap next to the 3B decode, and the vocoder
    takes one token sequence at a time), and the decode becomes one engine call
    holding all N.

    Every step of the prompt build is upstream's own method, called with the
    arguments `__call__` would have passed, so this is a re-ordering rather than
    a reimplementation. The one thing not reused is the music-tag branch: the
    recipe refuses those texts (`_check_request`), so `common_cosy_model` is the
    only vocoder that can be reached from here — the same conclusion `__call__`
    would come to, reached earlier.

    A request that fails validation, or whose completion the vocoder cannot use,
    costs its own clip. Only a call in which nothing was written raises.
    """
    import soundfile as sf
    import torch

    texts = list(texts)
    out_wavs = list(out_wavs)
    voices = list(voice_ids or ["default"] * len(texts))
    langs = list(languages or ["Auto"] * len(texts))

    rates = [None] * len(texts)
    first_error = ""
    engine = runtime.engine

    with runtime.lock:
        prompts, seeds, budgets, infos, slots = [], [], [], [], []
        for index, text in enumerate(texts):
            try:
                prompt_text = _check_request(runtime, text, voices[index],
                                             langs[index])
                # Memoised on the clip's identity; see `_memoise_prompt_wav`.
                (prompt_code, cosy_prompt_token, cosy_prompt_token_len,
                 speech_feat, speech_feat_len,
                 speech_embedding) = engine.preprocess_prompt_wav(str(voices[index]))
                # `prompt_speaker` is "" for a clone, exactly as `__call__` sets
                # it once it has swapped in the cloned speaker info.
                prompts.append(
                    engine.tokenize(text, prompt_text, "", prompt_code)
                )
                infos.append((cosy_prompt_token, cosy_prompt_token_len,
                              speech_feat, speech_feat_len, speech_embedding))
            except Exception as exc:
                first_error = first_error or f"{type(exc).__name__}: {exc}"
                continue
            seeds.append(_seed_for(text))
            budgets.append(_token_budget(text))
            slots.append(index)

        if prompts:
            produced = runtime.sampler.generate_many(prompts, seeds, budgets)
            for position, index in enumerate(slots):
                try:
                    tokens = produced[position]
                    if not tokens:
                        raise RuntimeError(
                            "Step-Audio-TTS produced no audio tokens"
                        )
                    (cosy_prompt_token, cosy_prompt_token_len, speech_feat,
                     speech_feat_len, speech_embedding) = infos[position]
                    # The flow-matching vocoder samples too, and it reads the
                    # global RNG. Seeded per clip so a clip's waveform does not
                    # depend on its position in the batch.
                    torch.manual_seed(seeds[position])
                    output_ids = torch.tensor(
                        [tokens], dtype=torch.long, device="cuda"
                    )
                    audio = engine.common_cosy_model.token_to_wav_offline(
                        output_ids - 65536,
                        speech_feat.to(torch.bfloat16),
                        speech_feat_len,
                        cosy_prompt_token,
                        cosy_prompt_token_len,
                        speech_embedding.to(torch.bfloat16),
                    )
                    samples = audio.detach().to(torch.float32).cpu().numpy()
                    if samples.ndim > 1:
                        samples = samples.squeeze()
                    if samples.size == 0:
                        raise RuntimeError(
                            "Step-Audio-TTS-3B returned an empty waveform"
                        )
                    sf.write(out_wavs[index], samples, _SAMPLE_RATE)
                    rates[index] = _SAMPLE_RATE
                except Exception as exc:
                    first_error = first_error or f"{type(exc).__name__}: {exc}"

    if not any(rates):
        raise RuntimeError(first_error or "Step-Audio-TTS-3B produced no audio")
    return rates
