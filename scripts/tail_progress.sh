#!/usr/bin/env bash
# Emits one line per meaningful pipeline event, correctly following across
# cycle-log rotation (datasetversion1_run_cycle{N}.log increments each retry
# cycle, so a plain `tail -F` on one filename would go stale once the
# supervisor starts the next cycle). Byte-offset tracked per file so nothing
# is missed or re-emitted across rotations.
set -uo pipefail

DATASET_VERSION="${1:-datasetversion1}"
PATTERN='^=== \[supervisor\]|^\[jarvis-remote\] (cell |complete|using)|cell failed|cell models|below target|no selected models support|died with|SIGSEGV|CUDA out of memory|OutOfMemoryError|completed_with_pending|PASSED|FAILED|Killed'

last_file=""
last_size=0

while true; do
  latest=$(ls -t /tmp/${DATASET_VERSION}_run_cycle*.log 2>/dev/null | head -1)
  if [ -n "$latest" ] && [ "$latest" != "$last_file" ]; then
    echo "=== [tail_progress] now following $latest ==="
    last_file="$latest"
    last_size=0
  fi
  if [ -n "$last_file" ]; then
    size=$(stat -c %s "$last_file" 2>/dev/null || echo 0)
    if [ "$size" -gt "$last_size" ]; then
      tail -c +"$((last_size + 1))" "$last_file" | grep -E "$PATTERN"
      last_size=$size
    fi
  fi
  if [ -f "/tmp/${DATASET_VERSION}_SUCCESS" ]; then
    echo "=== [tail_progress] SUCCESS marker present — pipeline fully complete ==="
    exit 0
  fi
  if ! tmux has-session -t dataset 2>/dev/null; then
    echo "=== [tail_progress] WARNING: no active 'dataset' tmux session and no success marker — pipeline may be down between watchdog checks ==="
  fi
  sleep 10
done
