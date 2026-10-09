"""Higgs TTS 3 (4B) — hand-written recipe.

Boson's Qwen3-based conversational TTS (8 codebooks at 25 fps, 24 kHz), with
Hindi among its 85 "polished" languages and zero-shot cloning from a reference
clip plus its transcript. The repository is weights only — no inference code —
and the supported runtimes are SGLang-Omni and vLLM-Omni. This uses vLLM-Omni's
offline `Omni` engine in-process: stage 0 (the talker) and stage 1 (the codec
decoder) run in one process with continuous batching, which is also the fast
path, so `synthesize_batch` hands a whole batch to one `engine.generate`.

ATTENTION. Upstream pins FlashInfer attention for speed, but FlashInfer
JIT-compiles its kernels with the system CUDA toolkit, which here (12.6) is too
old for sm_120 and refuses outright. Triton attention needs no toolkit and is
the default; `AXORY_HIGGS_ATTENTION` overrides it on a host with CUDA >= 12.9.

DEPLOY CONFIG. The auto-discovered profile reserves 0.6 + 0.25 of the GPU for
the two stages, and vLLM refuses to start unless that much is free. On a GPU
shared with other models that never holds, so the recipe writes its own copy
with the fractions from `AXORY_HIGGS_GPU_FRACTION` (stage 0) and a quarter of
that for stage 1. Everything else is upstream's high-throughput profile.

CLONING. The reference is encoded once per path with upstream's
`encode_reference_audio` and passed as `additional_information`; its transcript
(from the `.txt` sidecar) goes into the prompt, which upstream says materially
improves fidelity.
"""
PIP_PACKAGES = [
    "vllm==0.30.0",
    "vllm-omni==0.30.0",
    "soundfile",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES = []

MAX_BATCH = 32

import os

os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_MOE_USE_DEEP_GEMM", "0")
# vLLM-Omni's engine subprocesses see no device when FlashInfer builds its
# compilation context, so its arch list comes back empty and every JIT kernel
# refuses with "requires GPUs with sm75 or higher" on an sm_120 card. Naming
# the arch fixes that; the sampler is kept on vLLM's own path regardless,
# which needs no JIT build at all.
os.environ.setdefault("FLASHINFER_CUDA_ARCH_LIST", "12.0a")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
SAMPLE_RATE = 24000

_DEPLOY = """
async_chunk: false
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
stages:
  - stage_id: 0
    max_num_seqs: {seqs}
    gpu_memory_utilization: {frac0}
    enforce_eager: true
    attention_backend: {attn}
    trust_remote_code: true
    enable_prefix_caching: true
    async_scheduling: false
    max_num_batched_tokens: 8192
    max_model_len: 4096
    devices: "0"
    output_connectors:
      to_stage_1: connector_of_shared_memory
    default_sampling_params:
      temperature: 0.8
      top_p: 0.95
      top_k: 50
      max_tokens: 768
      repetition_penalty: 1.0
  - stage_id: 1
    max_num_seqs: {seqs}
    gpu_memory_utilization: {frac1}
    enforce_eager: true
    trust_remote_code: true
    enable_prefix_caching: false
    async_scheduling: false
    max_num_batched_tokens: 65536
    max_model_len: 65536
    devices: "0"
    input_connectors:
      from_stage_0: connector_of_shared_memory
    default_sampling_params:
      temperature: 0.0
      top_p: 1.0
      top_k: -1
      max_tokens: 65536
      repetition_penalty: 1.0
"""


class _Runtime:
    def __init__(self, engine, adapter, encode, delay):
        self.engine = engine
        self.adapter = adapter
        self.encode = encode
        self.delay = delay
        self._refs = {}

    def reference(self, voice_id: str):
        path = str(voice_id or "").strip()
        if not path or path.lower() in _UNSPECIFIED or not os.path.isfile(path):
            return None
        if path not in self._refs:
            import soundfile as sf

            wav, rate = sf.read(path, always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            codes = self.delay(self.encode(wav, int(rate)))
            text = ""
            sidecar = os.path.splitext(path)[0] + ".txt"
            if os.path.isfile(sidecar):
                with open(sidecar, encoding="utf-8") as handle:
                    text = handle.read().strip()
            self._refs[path] = (codes, text or None)
        return self._refs[path]


def load(hf_model_id: str, device: str):
    import tempfile

    from transformers import AutoTokenizer
    from vllm_omni import Omni
    from vllm_omni.model_executor.models.higgs_audio_v3.higgs_audio_v3_tokenizer import (
        HiggsAudioV3TokenizerAdapter,
        apply_delay_pattern,
        encode_reference_audio,
    )

    frac0 = float(os.getenv("AXORY_HIGGS_GPU_FRACTION", "0.22"))
    deploy = tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", prefix="higgs-deploy-", delete=False
    )
    deploy.write(_DEPLOY.format(
        seqs=MAX_BATCH, frac0=frac0, frac1=round(frac0 / 3, 3),
        attn=os.getenv("AXORY_HIGGS_ATTENTION", "TRITON_ATTN"),
    ))
    deploy.close()

    engine = Omni(model=hf_model_id, deploy_config=deploy.name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=True)
    return _Runtime(engine, HiggsAudioV3TokenizerAdapter(tokenizer),
                    encode_reference_audio, apply_delay_pattern)


def _prompt(runtime, text: str, voice_id: str):
    import torch

    ref = runtime.reference(voice_id)
    if ref is None:
        return {"prompt_token_ids": runtime.adapter.build_prompt(text)}
    codes, ref_text = ref
    ids = runtime.adapter.build_prompt(
        text, num_ref_tokens=int(codes.shape[0]), reference_text=ref_text,
    )
    ids, positions = runtime.adapter.prepare_prompt_for_engine(ids)
    return {
        "prompt_token_ids": ids,
        "additional_information": {
            "audio_input_ids": codes.to(torch.long),
            "audio_input_ids_mask": torch.ones(codes.shape[0], dtype=torch.bool),
            "audio_placeholder_positions": positions,
        },
    }


def _pcm(multimodal_output):
    import torch

    audio = multimodal_output.get("model_outputs")
    if audio is None:
        audio = multimodal_output.get("audio")
    if audio is None:
        return None
    if isinstance(audio, list):
        parts = [torch.as_tensor(a).float().cpu().reshape(-1) for a in audio if a is not None]
        if not parts:
            return None
        return torch.cat(parts).numpy()
    return torch.as_tensor(audio).float().cpu().reshape(-1).numpy()


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    import numpy as np
    import soundfile as sf

    prompts = [_prompt(runtime, t, v) for t, v in zip(texts, voice_ids)]
    outputs = runtime.engine.generate(prompts)
    # vLLM returns finished requests in completion order; request ids are the
    # submission index, so sort on them before pairing with the file names.
    def order(item):
        try:
            return int(str(getattr(item, "request_id", "0")).split("_")[0].split("-")[-1])
        except ValueError:
            return 0
    if len(outputs) == len(prompts):
        try:
            outputs = sorted(outputs, key=order)
        except Exception:
            pass

    rates = []
    for output, out_wav in zip(outputs, out_wavs):
        try:
            pcm = _pcm(output.outputs[0].multimodal_output)
        except Exception:
            pcm = None
        if pcm is None or pcm.size == 0:
            rates.append(None)
            continue
        sf.write(out_wav, np.clip(pcm, -1.0, 1.0).astype(np.float32), SAMPLE_RATE)
        rates.append(SAMPLE_RATE)
    if not any(rates):
        raise RuntimeError("Higgs TTS 3 produced no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [voice_id], [language])[0]
    if rate is None:
        raise RuntimeError("Higgs TTS 3 produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(runtime, list(texts), list(out_wavs), list(voice_ids), list(languages))
