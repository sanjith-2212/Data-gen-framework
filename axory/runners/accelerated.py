"""vLLM and SGLang backends for the codec-LM text-to-speech models.

The allocation sheet recommends vLLM for 16 models and SGLang for 8. Those
recommendations only make sense for one architecture family: models where a
plain causal language model emits *audio* tokens into its ordinary vocabulary,
and a small neural codec turns those tokens back into a waveform. Orpheus,
and the Llama- and Qwen-backbone TTS models that copy its design, all work this
way. For that family the LM is the entire cost, it is a standard decoder-only
transformer, and serving it through a continuous-batching engine is a real
multiple in throughput rather than a rewrite for its own sake.

For everything else in the catalog — diffusion vocoders, flow-matching models,
VITS descendants, the encoder-decoder Whisper-shaped ones — vLLM has nothing to
offer, because there is no autoregressive text-token bottleneck to batch. Those
models get their throughput from running many instances at once (`runners.pool`)
and from whatever batch API they expose natively.

So this module is deliberately narrow, and honest about it. A model reaches an
accelerated backend only when it carries an `accel` descriptor saying where its
audio tokens live and which codec decodes them. Everything else raises at
construction, `registry.build_backend` catches it, logs the reason, and falls
back to the generic solver. That failure is expected and routine — it is not a
bug, and the smoke test records which models actually got the fast path so the
final report can state the real number instead of the aspirational one.

Global variables:
    ENGINE_MODULES: engine name -> importable module that must be present.
    DEFAULT_MAX_TOKENS: generation ceiling, ~11 s of audio at 7 tokens/frame.
"""
from __future__ import annotations

import importlib.util
import time
from typing import Any, Sequence

import numpy as np

from axory.logging_setup import get_logger
from axory.runners.base import (
    Backend,
    BackendError,
    BackendInfo,
    GatedRepoError,
    SynthRequest,
    SynthResult,
    free_gpu_memory,
)

log = get_logger("axory.runners.accelerated")

ENGINE_MODULES = {"vllm": "vllm", "sglang": "sglang"}

# 11 s is the operator's hard clip ceiling. At 24 kHz with SNAC's 7 tokens per
# ~12.5 ms frame that is roughly 6 200 tokens; the extra headroom covers codecs
# with denser frame rates without letting a runaway generation spin forever.
DEFAULT_MAX_TOKENS = 7000

_MIN_AUDIO_TOKENS = 28          # fewer than four frames is never real speech
_DEFAULT_TEMPERATURE = 0.6
_DEFAULT_TOP_P = 0.9
_DEFAULT_REPETITION_PENALTY = 1.1


def engine_available(engine: str) -> bool:
    """Is the acceleration engine importable in this interpreter?

    Checked without importing: `import vllm` costs several seconds and pulls in
    CUDA context creation, which is wasted work in the common case where the
    model is going to fall back to the solver anyway.
    """
    module = ENGINE_MODULES.get(engine)
    if not module:
        return False
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


class AcceleratedBackend(Backend):
    """Shared logic for the codec-LM family: prompt in, audio tokens out, decode.

    Subclasses supply only the engine: how to load it, and how to turn a list of
    prompts into a list of token-id lists. The prompt construction, the audio
    token extraction and the codec decode are identical either way, and getting
    them wrong is where the silent corruption lives — so they live here once.
    """

    engine_name = ""

    def __init__(self, spec: dict) -> None:
        accel = dict(spec.get("extra", {}).get("accel") or {})
        if not accel:
            # Not an error worth a stack trace: most models legitimately have no
            # accelerated path. The registry turns this into a fallback.
            raise BackendError(
                f"{spec.get('name')} has no `accel` descriptor; "
                f"{self.engine_name} cannot serve it"
            )
        if not engine_available(self.engine_name):
            raise BackendError(f"{self.engine_name} is not installed in this environment")

        super().__init__(BackendInfo(
            name=spec["name"],
            engine=self.engine_name,
            repo_id=spec["repo_id"],
            device=spec.get("device", "cuda:0"),
            sample_rate=int(accel.get("sample_rate", 24000)),
            supports_batch=True,
            supports_cloning=bool(spec.get("supports_cloning", False)),
            max_batch=int(accel.get("max_batch", 32)),
        ))
        self.spec = spec
        self.accel = accel
        self.repo_id = spec["repo_id"]
        self.gpu_fraction = float(spec.get("gpu_fraction", 0.85))
        self._engine: Any = None
        self._tokenizer: Any = None
        self._codec: Any = None
        self.info.extra["accel"] = True

    # -- engine hooks -------------------------------------------------------

    def _load_engine(self) -> None:
        raise NotImplementedError

    def _generate(self, prompts: Sequence[str], seeds: Sequence[int]) -> list[list[int]]:
        raise NotImplementedError

    def _close_engine(self) -> None:
        raise NotImplementedError

    # -- lifecycle ----------------------------------------------------------

    def load(self) -> None:
        if self._loaded:
            return
        started = time.time()
        try:
            self._load_tokenizer()
            self._load_engine()
            self._load_codec()
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            lowered = message.lower()
            if "gated" in lowered or "401" in lowered or "403" in lowered:
                raise GatedRepoError(message[:600]) from exc
            raise BackendError(
                f"{self.engine_name} could not load {self.repo_id}: {message}"[:600]
            ) from exc
        self._loaded = True
        log.info(
            "%s serving %s via %s in %.1fs (sr=%d, max_batch=%d)",
            self.info.name, self.repo_id, self.engine_name,
            time.time() - started, self.info.sample_rate, self.info.max_batch,
        )

    def _load_tokenizer(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.accel.get("tokenizer_repo", self.repo_id), trust_remote_code=True
        )

    def _load_codec(self) -> None:
        """Load the codec that turns audio tokens back into samples."""
        repo = self.accel.get("codec_repo")
        if not repo:
            raise BackendError("accel descriptor has no `codec_repo`")
        kind = (self.accel.get("codec_kind") or "").lower()

        if kind == "snac":
            from snac import SNAC  # type: ignore[import-not-found]

            self._codec = SNAC.from_pretrained(repo).eval().to("cuda")
        else:
            import torch
            from transformers import AutoModel

            self._codec = (
                AutoModel.from_pretrained(repo, trust_remote_code=True)
                .eval()
                .to("cuda", dtype=torch.float32)
            )
        self.info.extra["codec"] = f"{kind or 'auto'}:{repo}"

    def close(self) -> None:
        try:
            self._close_engine()
        except Exception as exc:
            log.debug("closing %s engine failed: %s", self.engine_name, exc)
        self._engine = None
        self._codec = None
        self._tokenizer = None
        self._loaded = False
        free_gpu_memory()

    # -- prompting ----------------------------------------------------------

    def _prompt_for(self, request: SynthRequest) -> str:
        """Render one request into the model's prompt format.

        The template comes from the descriptor rather than being hard-coded,
        because the one thing these models never agree on is their control
        tokens — and a prompt that is subtly wrong produces confident garbage
        rather than an error.
        """
        template = self.accel.get(
            "prompt_template", "{voice}: {text}"
        )
        voice = request.speaker if request.speaker != "default" else self.accel.get(
            "default_voice", "tara"
        )
        rendered = template.format(
            text=request.text.strip(), voice=voice, language=request.language
        )
        if not self.accel.get("chat_template"):
            return rendered
        # Some of these models were fine-tuned as chat models and only emit
        # audio after their own generation header. Rendering that by hand means
        # copying a Jinja template that the checkpoint can change under us, so
        # ask the tokenizer that shipped with the weights.
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": rendered}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # -- decoding -----------------------------------------------------------

    def _audio_tokens(self, token_ids: Sequence[int]) -> list[int]:
        """Strip the descriptor's offset and keep only in-range audio tokens.

        Codec-LM models put their audio codes in a contiguous block at the top
        of the text vocabulary. Anything outside that block is a stray text
        token — usually the model trying to talk instead of sing — and including
        it would index past the end of the codebook.
        """
        offset = int(self.accel.get("token_offset", 0))
        size = int(self.accel.get("codebook_size", 4096))
        books = int(self.accel.get("codebooks", 7))
        span = size * books
        codes: list[int] = []
        for token in token_ids:
            shifted = int(token) - offset
            if 0 <= shifted < span:
                codes.append(shifted)
        # Only whole frames decode; a trailing partial frame is noise.
        usable = (len(codes) // books) * books
        return codes[:usable]

    def _decode(self, codes: Sequence[int]) -> np.ndarray:
        import torch

        books = int(self.accel.get("codebooks", 7))
        size = int(self.accel.get("codebook_size", 4096))
        frames = len(codes) // books
        if frames < 4:
            raise BackendError(f"only {frames} codec frame(s) generated")

        grid = np.asarray(codes, dtype=np.int64).reshape(frames, books)
        # Each codebook occupies its own slice of the flat id space, so undo the
        # per-position stride before handing the ids to the codec.
        grid = grid - (np.arange(books, dtype=np.int64) * size)[None, :]
        if grid.min() < 0 or grid.max() >= size:
            raise BackendError("codec ids out of range after de-interleaving")

        kind = (self.accel.get("codec_kind") or "").lower()
        with torch.inference_mode():
            if kind == "snac":
                # SNAC is hierarchical: 1, 2 and 4 codes per frame across the
                # three levels, interleaved in that order within each frame.
                layers = [
                    torch.tensor(grid[:, [0]].reshape(1, -1), device="cuda"),
                    torch.tensor(grid[:, [1, 4]].reshape(1, -1), device="cuda"),
                    torch.tensor(grid[:, [2, 3, 5, 6]].reshape(1, -1), device="cuda"),
                ]
                waveform = self._codec.decode(layers)
            else:
                stack = torch.tensor(grid.T[None, :, :], device="cuda")
                waveform = self._codec.decode(stack)
                if hasattr(waveform, "audio_values"):
                    waveform = waveform.audio_values
        return np.asarray(waveform.squeeze().float().cpu().numpy(), dtype=np.float32)

    # -- inference ----------------------------------------------------------

    def synthesize(self, requests: Sequence[SynthRequest]) -> list[SynthResult]:
        if not self._loaded:
            raise BackendError(f"{self.info.name} used before load()")
        if not requests:
            return []

        started = time.time()
        prompts = [self._prompt_for(r) for r in requests]
        try:
            outputs = self._generate(prompts, [r.seed for r in requests])
        except Exception as exc:
            # A whole-batch engine failure is not attributable to one request,
            # so every request in it fails with the same reason rather than
            # silently vanishing.
            detail = f"{type(exc).__name__}: {exc}"[:500]
            log.error("%s batch of %d failed: %s", self.info.name, len(requests), detail)
            return [
                SynthResult(clip_id=r.clip_id, error=detail,
                            elapsed_sec=time.time() - started)
                for r in requests
            ]

        share = (time.time() - started) / max(1, len(requests))
        results: list[SynthResult] = []
        for request, token_ids in zip(requests, outputs):
            try:
                codes = self._audio_tokens(token_ids)
                if len(codes) < _MIN_AUDIO_TOKENS:
                    raise BackendError(
                        f"model emitted {len(codes)} audio token(s); expected speech"
                    )
                samples = self._decode(codes)
                results.append(SynthResult(
                    clip_id=request.clip_id, samples=samples,
                    sample_rate=self.info.sample_rate, elapsed_sec=share,
                ))
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                log.warning("decode failed for %s: %s", request.clip_id, detail)
                results.append(SynthResult(
                    clip_id=request.clip_id, error=detail[:500], elapsed_sec=share,
                ))
        return results


class VLLMBackend(AcceleratedBackend):
    """Continuous-batching engine. The default for the LLM-backbone models."""

    engine_name = "vllm"

    def _load_engine(self) -> None:
        from vllm import LLM  # type: ignore[import-not-found]

        max_len = int(self.accel.get("max_model_len", 4096))
        # Omitted rather than passed as None. `ModelConfig.seed` is a strict int
        # in this vLLM, so `seed=None` — which is what the unseeded default used
        # to become — fails pydantic validation before the engine is built and
        # the whole row reads as "vllm could not load <repo>". Leaving the kwarg
        # out is the documented way to ask for the engine's own default.
        seed = int(self.spec.get("seed", 0))
        self._engine = LLM(
            model=self.repo_id,
            dtype=self.accel.get("dtype", "bfloat16"),
            # Instances share a GPU, so the arena has to be a fraction of it;
            # vLLM's 0.9 default would let the first instance take the card.
            gpu_memory_utilization=self.gpu_fraction,
            max_model_len=max_len,
            enforce_eager=bool(self.accel.get("enforce_eager", False)),
            trust_remote_code=True,
            disable_log_stats=True,
            **({"seed": seed} if seed else {}),
        )

    def _generate(self, prompts: Sequence[str], seeds: Sequence[int]) -> list[list[int]]:
        from vllm import SamplingParams  # type: ignore[import-not-found]

        params = [
            SamplingParams(
                temperature=float(self.accel.get("temperature", _DEFAULT_TEMPERATURE)),
                top_p=float(self.accel.get("top_p", _DEFAULT_TOP_P)),
                repetition_penalty=float(
                    self.accel.get("repetition_penalty", _DEFAULT_REPETITION_PENALTY)
                ),
                max_tokens=int(self.accel.get("max_tokens", DEFAULT_MAX_TOKENS)),
                # Below four frames there is no audio to decode, and these
                # models will happily stop on the first token if the prompt
                # confuses them.
                min_tokens=int(self.accel.get("min_tokens", _MIN_AUDIO_TOKENS)),
                stop_token_ids=self.accel.get("stop_token_ids") or None,
                seed=int(seed) or None,
            )
            for seed in seeds
        ]
        completions = self._engine.generate(list(prompts), params, use_tqdm=False)
        return [list(completion.outputs[0].token_ids) for completion in completions]

    def _close_engine(self) -> None:
        if self._engine is None:
            return
        try:
            from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
                destroy_model_parallel,
            )

            destroy_model_parallel()
        except Exception:
            pass
        del self._engine


class SGLangBackend(AcceleratedBackend):
    """SGLang's offline engine, for the models the sheet recommends it for.

    Functionally interchangeable with vLLM here — the sheet's per-model choice
    reflects which project upstream tested against, not a difference this code
    needs to care about.
    """

    engine_name = "sglang"

    def _load_engine(self) -> None:
        import sglang as sgl  # type: ignore[import-not-found]

        self._engine = sgl.Engine(
            model_path=self.repo_id,
            dtype=self.accel.get("dtype", "bfloat16"),
            mem_fraction_static=self.gpu_fraction,
            context_length=int(self.accel.get("max_model_len", 4096)),
            trust_remote_code=True,
            log_level="warning",
            disable_cuda_graph=bool(self.accel.get("enforce_eager", False)),
        )

    def _generate(self, prompts: Sequence[str], seeds: Sequence[int]) -> list[list[int]]:
        params = {
            "temperature": float(self.accel.get("temperature", _DEFAULT_TEMPERATURE)),
            "top_p": float(self.accel.get("top_p", _DEFAULT_TOP_P)),
            "repetition_penalty": float(
                self.accel.get("repetition_penalty", _DEFAULT_REPETITION_PENALTY)
            ),
            "max_new_tokens": int(self.accel.get("max_tokens", DEFAULT_MAX_TOKENS)),
            "min_new_tokens": int(self.accel.get("min_tokens", _MIN_AUDIO_TOKENS)),
        }
        stops = self.accel.get("stop_token_ids")
        if stops:
            params["stop_token_ids"] = list(stops)

        outputs = self._engine.generate(list(prompts), params)
        if isinstance(outputs, dict):
            outputs = [outputs]

        token_lists: list[list[int]] = []
        for output in outputs:
            meta = output.get("meta_info", {}) or {}
            ids = meta.get("output_token_ids") or meta.get("output_ids")
            if ids is None:
                # Older builds return only text; re-tokenising is lossy for
                # audio tokens, so treat it as a hard failure rather than
                # decoding something that is quietly wrong.
                raise BackendError(
                    "sglang did not return output token ids; "
                    "audio tokens cannot be recovered from text"
                )
            token_lists.append([int(i) for i in ids])
        return token_lists

    def _close_engine(self) -> None:
        if self._engine is None:
            return
        try:
            self._engine.shutdown()
        except Exception:
            pass


def describe_support(spec: dict) -> dict:
    """Report whether a model can actually take its recommended fast path.

    Used by the smoke test so the run report can distinguish "the sheet
    recommends vLLM" from "vLLM is serving it", which are not the same claim.
    """
    from axory.runners.registry import normalise_framework

    framework = normalise_framework(spec.get("framework", ""))
    has_descriptor = bool((spec.get("extra") or {}).get("accel"))
    installed = engine_available(framework) if framework != "none" else False
    if framework == "none":
        reason = "sheet recommends no acceleration"
    elif not installed:
        reason = f"{framework} is not installed"
    elif not has_descriptor:
        reason = "no accel descriptor for this model's audio token layout"
    else:
        reason = "accelerated"
    return {
        "framework": framework,
        "engine_installed": installed,
        "has_descriptor": has_descriptor,
        "accelerated": bool(framework != "none" and installed and has_descriptor),
        "reason": reason,
    }
