#!/usr/bin/env bash
# One-time Jarvis VM setup: venv, CUDA PyTorch, uv, and project deps.
set -euo pipefail

ROOT="${1:-$HOME/Framework_for_datageneration}"
cd "$ROOT"

echo "[setup] working directory: $ROOT"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[setup] python3 not found" >&2
  exit 1
fi

if ! python3 -m venv --help >/dev/null 2>&1; then
  echo "[setup] installing python3-venv"
  sudo apt-get update -qq
  sudo apt-get install -y python3-venv
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

python -m pip install --upgrade pip wheel setuptools

# uv is required for hf_tts isolated-env recipes.
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install -q uv
fi

python -m pip install -r requirements.txt
python -m pip install -q uroman phonemizer espeakng-loader accelerate

if ! command -v espeak-ng >/dev/null 2>&1 && ! command -v espeak >/dev/null 2>&1; then
  echo "[setup] installing espeak-ng (required by VITS / phonemizer models)"
  sudo apt-get update -qq
  sudo apt-get install -y espeak-ng
fi

# Reinstall a CUDA wheel that matches typical Jarvis images (CUDA 12.1).
python -m pip uninstall -y torch torchvision torchaudio llama-cpp-scripts 2>/dev/null || true
rm -rf .venv/lib/python3.10/site-packages/torch*
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

python - <<'PY'
import torch
print(f"[setup] torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[setup] cuda_device={torch.cuda.get_device_name(0)}")
PY

echo "[setup] done"
