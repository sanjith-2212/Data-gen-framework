#!/usr/bin/env bash
# Self-healing check: starts the supervised pipeline run if it isn't already
# running and hasn't already finished successfully. Meant to be invoked
# periodically by cron (see scripts/install_watchdog_cron.sh) so a VM reboot
# or an unexpected crash of the supervisor itself gets noticed and restarted
# without a human watching a terminal.
set -uo pipefail

cd "$(dirname "$0")/.."

DATASET_VERSION="${1:-datasetversion1}"
# Passed through as env vars to run_until_complete.sh (see that script for
# what each controls) so a watchdog-triggered restart keeps the same
# concurrency/GPU/checkpoint-namespacing config as the run it's replacing,
# instead of silently falling back to single-worker defaults.
WORKERS_PER_CELL="${WORKERS_PER_CELL:-1}"
GPU_COUNT="${GPU_COUNT:-1}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-}"
SUCCESS_MARKER="/tmp/${DATASET_VERSION}_SUCCESS"
TMUX_SESSION="dataset"

if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  echo "[watchdog] $(date -u +%FT%TZ) session '${TMUX_SESSION}' already running — nothing to do"
  exit 0
fi

if [ -f "$SUCCESS_MARKER" ]; then
  echo "[watchdog] $(date -u +%FT%TZ) ${SUCCESS_MARKER} exists — pipeline already completed successfully, not restarting"
  exit 0
fi

echo "[watchdog] $(date -u +%FT%TZ) no active session and no success marker — starting supervised run"
tmux new-session -d -s "$TMUX_SESSION" \
  "cd $(pwd) && WORKERS_PER_CELL='${WORKERS_PER_CELL}' GPU_COUNT='${GPU_COUNT}' CHECKPOINT_TAG='${CHECKPOINT_TAG}' ./scripts/run_until_complete.sh '${DATASET_VERSION}'; \
   if [ \$? -eq 0 ]; then touch '${SUCCESS_MARKER}'; fi"
echo "[watchdog] started tmux session '${TMUX_SESSION}' (workers_per_cell=${WORKERS_PER_CELL} gpu_count=${GPU_COUNT} checkpoint_tag=${CHECKPOINT_TAG})"
