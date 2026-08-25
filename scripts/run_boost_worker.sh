#!/usr/bin/env bash
# Processes each boost-created pipeline_run_id's jobs sequentially (one worker
# invocation at a time) so it doesn't pile GPU/VRAM pressure on top of the main
# discovery pipeline running concurrently in the 'dataset' tmux session.
set -uo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export PYTHONUNBUFFERED=1
export S3_LAYOUT=hierarchical
export PURGE_MODEL_CACHE=1
export MIN_DURATION_SEC="${MIN_DURATION_SEC:-5}"

for run_id in "$@"; do
  echo "=== [boost-worker] starting $run_id at $(date -u +%FT%TZ) ==="
  python -u -m pipeline worker --worker-id "boost-$run_id" --pipeline-run-id "$run_id"
  echo "=== [boost-worker] finished $run_id ==="
done

echo "=== [boost-worker] all boost runs processed ==="
