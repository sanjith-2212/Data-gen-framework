"""ZONOS2 — hand-written recipe.

Zyphra's MoE TTS (UTF-8 byte text in, DAC tokens out, 44.1 kHz), cloning from
an ECAPA/Qwen3 speaker embedding. Hindi is in its tier-3 language set. There is
no `transformers` path: inference runs on Zyphra's own Mini-SGLang engine, used
here through its offline `TTSLLM` class, which batches a list of prompts with
continuous batching — the fast path, and the reason `synthesize_batch` exists.

ENVIRONMENT. Installed from the GitHub source with the versions its `uv.lock`
pins, because `sgl_kernel` and `flashinfer` are compiled against one torch:
torch 2.9.1 (PyPI's default wheel is cu128, which has sm_120 kernels), sgl-kernel
0.3.20, flashinfer 0.5.3 with its cu128 JIT cache wheel, transformers 4.57.3.

THREE LOCAL ADAPTATIONS.

* The engine calls `init_process_group(init_method="tcp://127.0.0.1:23333")`
  even at TP=1, a fixed port, so a second instance on the host would fail to
  bind. `EngineConfig.distributed_addr` is replaced with a free port per
  process before the engine is built.
* The KV cache is sized from `memory_ratio * free_memory` at load time, which
  on a shared GPU means whichever instance loads first takes almost all of it.
  It is pinned instead with `num_page_override`, enough for `_MAX_RUNNING`
  concurrent requests of `_TOKENS_PER_REQUEST` each.
* Text normalisation is off: upstream's NeMo grammars cover only en/fr/de/es/
  it/pt/ja/zh/ko, and `generate` raises for any other language with it on.
  Corpus text reaches us already cleaned.

LIBNUMA. `sgl_kernel`'s extension links against `libnuma.so.1`, which this host
does not have and cannot install (no root). `_ensure_libnuma` fetches Ubuntu's
`libnuma1` package once, unpacks the library into the venv, and loads it with
`RTLD_GLOBAL` before `sgl_kernel` is imported, so the dynamic loader finds the
soname already resident. Hosts that have the library skip all of it.

Reference audio is read with soundfile and embedded once per path; the
embedding model runs on the CPU (upstream's default) so it never competes with
the engine's preallocated memory.
"""
PIP_PACKAGES = [
    "torch==2.9.1",
    "torchaudio==2.9.1",
    "sgl-kernel==0.3.20",
    "flashinfer-python==0.5.3",
    "flashinfer-cubin==0.5.3",
    "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.5.3/flashinfer_jit_cache-0.5.3+cu128-cp39-abi3-manylinux_2_28_x86_64.whl",
    "transformers==4.57.3",
    "apache-tvm-ffi==0.1.8.post2",
    "nvidia-cutlass-dsl==4.3.1",
    "kernels==0.12.1",
    "pynini==2.1.6",
    "git+https://github.com/Zyphra/ZONOS2.git",
    "soundfile",
    "zstandard",
]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES = []

MAX_BATCH = 64

import os

_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
# 86 frames/s of DAC at 44.1 kHz; an 11 s clip is ~950 frames plus a short
# prompt, so 1,536 is ample and bounds a runaway sample.
_MAX_TOKENS = 1024
_TOKENS_PER_REQUEST = 1536
_MAX_RUNNING = 64


_LIBNUMA_DEB = (
    "http://archive.ubuntu.com/ubuntu/pool/main/n/numactl/"
    "libnuma1_2.0.14-3ubuntu2_amd64.deb"
)


def _ensure_libnuma() -> None:
    import ctypes
    import ctypes.util
    import io
    import sys
    import tarfile
    import urllib.request

    if ctypes.util.find_library("numa"):
        return
    target = os.path.join(sys.prefix, "lib", "libnuma.so.1")
    if not os.path.isfile(target):
        data = urllib.request.urlopen(_LIBNUMA_DEB, timeout=120).read()
        if data[:8] != b"!<arch>\n":
            raise RuntimeError("libnuma1 download is not a .deb archive")
        pos, payload, member = 8, None, ""
        while pos < len(data):
            member = data[pos:pos + 16].decode().strip()
            size = int(data[pos + 48:pos + 58].decode().strip())
            body = data[pos + 60:pos + 60 + size]
            pos += 60 + size + (size % 2)
            if member.startswith("data.tar"):
                payload = body
                break
        if payload is None:
            raise RuntimeError("libnuma1 .deb has no data.tar member")
        if member.endswith(".zst"):
            import zstandard

            payload = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload)).read()
        elif member.endswith(".xz"):
            import lzma

            payload = lzma.decompress(payload)
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            real = next(m for m in archive.getmembers()
                        if m.isfile() and "/libnuma.so.1" in m.name)
            blob = archive.extractfile(real).read()
        tmp = target + ".part"
        with open(tmp, "wb") as handle:
            handle.write(blob)
        os.replace(tmp, target)
    ctypes.CDLL(target, mode=ctypes.RTLD_GLOBAL)


_CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
_CUDA_PARTS = (
    "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz",
    "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz",
    "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz",
)


def _ensure_cuda_home() -> None:
    """ZONOS2 JIT-compiles kernels with nvcc; the host toolkit (12.6) cannot
    target sm_120. Build a minimal CUDA 12.8 home from NVIDIA's redistributable
    archives inside the venv once, and point CUDA_HOME at it."""
    import sys
    import tarfile
    import urllib.request

    home = os.path.join(sys.prefix, "cuda-12.8")
    if not os.path.isfile(os.path.join(home, "bin", "nvcc")):
        os.makedirs(home, exist_ok=True)
        for part in _CUDA_PARTS:
            local = os.path.join(home, os.path.basename(part))
            urllib.request.urlretrieve(_CUDA_REDIST + part, local)
            with tarfile.open(local) as archive:
                for member in archive.getmembers():
                    pieces = member.name.split("/", 1)
                    if len(pieces) < 2 or not pieces[1]:
                        continue
                    member.name = pieces[1]
                    archive.extract(member, home)
            os.remove(local)
        lib = os.path.join(home, "lib")
        if os.path.isdir(lib) and not os.path.exists(os.path.join(home, "lib64")):
            os.symlink(lib, os.path.join(home, "lib64"))
    os.environ["CUDA_HOME"] = home
    os.environ["PATH"] = os.path.join(home, "bin") + os.pathsep + os.environ.get("PATH", "")


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Runtime:
    def __init__(self, tts):
        self.tts = tts
        self.rate = 44100
        self._embeddings = {}

    def embedding(self, voice_id: str):
        path = str(voice_id or "").strip()
        if not path or path.lower() in _UNSPECIFIED or not os.path.isfile(path):
            return None
        if path not in self._embeddings:
            import soundfile as sf
            import torch

            samples, rate = sf.read(path, dtype="float32", always_2d=True)
            wav = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
            self._embeddings[path] = self.tts.embed_speaker(wav, int(rate))
        return self._embeddings[path]


def load(hf_model_id: str, device: str):
    _ensure_libnuma()
    _ensure_cuda_home()

    import torch
    from zonos2.engine import config as engine_config

    port = _free_port()
    engine_config.EngineConfig.distributed_addr = property(
        lambda self: f"tcp://127.0.0.1:{port}"
    )

    from zonos2.tts import TTSLLM

    tts = TTSLLM(
        model_path=hf_model_id,
        dtype=torch.bfloat16,
        max_running_req=_MAX_RUNNING,
        num_page_override=_MAX_RUNNING * _TOKENS_PER_REQUEST,
        cuda_graph_max_bs=_MAX_RUNNING,
    )
    return _Runtime(tts)


def _run(runtime, texts, out_wavs, voice_ids, languages) -> list:
    import numpy as np
    import soundfile as sf
    from zonos2.message import TTSSamplingParams

    embeddings = [runtime.embedding(v) for v in voice_ids]
    results = runtime.tts.generate(
        list(texts),
        TTSSamplingParams(max_tokens=_MAX_TOKENS),
        text_normalization=False,
        speaker_embedding=embeddings,
    )
    rates = []
    for result, out_wav in zip(results, out_wavs):
        audio = result.get("audio") if result else None
        if not audio:
            rates.append(None)
            continue
        samples = np.frombuffer(audio, dtype=np.float32)
        if samples.size == 0:
            rates.append(None)
            continue
        rate = int(result.get("sample_rate") or runtime.rate)
        sf.write(out_wav, samples, rate)
        rates.append(rate)
    if not any(rates):
        raise RuntimeError("ZONOS2 produced no audio for any item in the batch")
    return rates


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = _run(runtime, [text], [out_wav], [voice_id], [language])[0]
    if rate is None:
        raise RuntimeError("ZONOS2 produced no audio for this text")
    return rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    return _run(runtime, list(texts), list(out_wavs), list(voice_ids), list(languages))
