#!/usr/bin/env bash
# Usage: ./pipeline.sh run elevenlabs --samples 20
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .venv/Scripts/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/Scripts/activate
elif [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
exec python -m pipeline "$@"
