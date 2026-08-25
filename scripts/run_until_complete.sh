#!/usr/bin/env bash
# Unattended supervisor for the Jarvis dataset pipeline: re-invokes the
# orchestrator until every (type, language) cell is genuinely "completed", or
# a hard cycle cap is hit. No human needs to notice a partial/failed cell and
# manually re-run it — this loop does that automatically.
#
# The orchestrator's own checkpoint already skips cells whose status is
# exactly "completed", so re-invoking it is cheap after the first cycle: only
# cells left in "failed"/"completed_with_pending"/"reopened_for_rerun" get
# reattempted, not the whole dataset from scratch.
#
# Usage: scripts/run_until_complete.sh [dataset_version]
# Env overrides: MAX_CYCLES (default 6), COOLDOWN_SECONDS (default 90)
set -uo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

DATASET_VERSION="${1:-datasetversion1}"
# CHECKPOINT_TAG distinguishes this machine's S3 checkpoint from another
# machine's when several VMs share the same DATASET_VERSION (so their sample
# data merges into one S3 prefix) but must not stomp each other's checkpoint
# file. Also used to keep local /tmp paths distinct per machine, purely for
# clarity when debugging later -- separate VMs already have separate
# filesystems, so this isn't required for correctness, just readability.
CHECKPOINT_TAG="${CHECKPOINT_TAG:-}"
CHECKPOINT="/tmp/${DATASET_VERSION}${CHECKPOINT_TAG:+_$CHECKPOINT_TAG}_ckpt.json"
MAX_CYCLES="${MAX_CYCLES:-6}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-90}"
# >1 opts into intra-cell worker concurrency (see jarvis_orchestrator.py's
# _run_subprocess_pool); GPU_COUNT rounds-robins CUDA_VISIBLE_DEVICES across
# that many workers so a multi-GPU box doesn't silently pile every worker
# onto GPU 0 (hf_tts_solver.py::_pick_device() hardcodes "cuda:0").
WORKERS_PER_CELL="${WORKERS_PER_CELL:-1}"
GPU_COUNT="${GPU_COUNT:-1}"

export PYTHONUNBUFFERED=1
export S3_LAYOUT=hierarchical
export PURGE_MODEL_CACHE=1
# Do NOT default this to 5 — validator.py's own per-utterance-kind floors
# (0.3s normal / 0.2s single / 1.0s near_silent) are correct; a blanket 5s
# floor here used to quarantine perfectly valid ~4.5-4.9s sentences as "too
# short," driving real sources into circuit-breaker pauses over a validation
# bug rather than an actual model problem. Only set it if the caller wants an
# explicit override.
if [ -n "${MIN_DURATION_SEC:-}" ]; then
  export MIN_DURATION_SEC
fi

cycle_log=""

for cycle in $(seq 1 "$MAX_CYCLES"); do
  cycle_log="/tmp/${DATASET_VERSION}_run_cycle${cycle}.log"
  echo "=== [supervisor] cycle ${cycle}/${MAX_CYCLES} starting at $(date -u +%FT%TZ) ==="

  python -u jarvis_orchestrator.py --remote-mode \
    --dataset-version "$DATASET_VERSION" \
    --checkpoint "$CHECKPOINT" \
    --checkpoint-tag "$CHECKPOINT_TAG" \
    --workers-per-cell "$WORKERS_PER_CELL" \
    --gpu-count "$GPU_COUNT" \
    --model-count 50 --samples-per-model 50 \
    --languages en,es,ru,hi,zh,fr,de,pt,it,uk \
    --types normal,noise,mixed,single \
    --discover-limit 80 --discover-step 40 --discover-max-limit 800 \
    2>&1 | tee "$cycle_log"

  exit_code=${PIPESTATUS[0]}
  echo "=== [supervisor] cycle ${cycle} finished, orchestrator exit=${exit_code} ==="

  echo "=== [supervisor] reconciling cross-provider transcript coverage ==="
  python -u reconcile_transcript_coverage.py \
    --dataset-version "$DATASET_VERSION" --samples-per-model 50 \
    2>&1 | tee -a "$cycle_log"

  incomplete=$(python - "$CHECKPOINT" "$DATASET_VERSION" <<'PYEOF'
import json, sys
checkpoint_path, dataset_version = sys.argv[1], sys.argv[2]
try:
    ckpt = json.load(open(checkpoint_path, encoding="utf-8"))
except FileNotFoundError:
    print(999)
    raise SystemExit
types = ["normal", "noise", "mixed", "single"]
langs = ["en", "es", "ru", "hi", "zh", "fr", "de", "pt", "it", "uk"]
n = 0
for t in types:
    for l in langs:
        cid = f"{dataset_version}__{t}__{l}"
        status = ckpt.get("cells", {}).get(cid, {}).get("status")
        if status != "completed":
            n += 1
print(n)
PYEOF
)
  echo "=== [supervisor] cells not yet 'completed': ${incomplete} ==="

  if [ "$incomplete" -eq 0 ]; then
    echo "=== [supervisor] ALL CELLS COMPLETE after cycle ${cycle} — running validation gate ==="
    python -u dataset_validate.py --dataset-version "$DATASET_VERSION" --log-path "$cycle_log"
    validate_exit=$?
    if [ "$validate_exit" -eq 0 ]; then
      echo "=== [supervisor] validation PASSED — done ==="
      exit 0
    else
      echo "=== [supervisor] validation FAILED — see report, treating as incomplete and retrying ==="
    fi
  fi

  if [ "$cycle" -lt "$MAX_CYCLES" ]; then
    echo "=== [supervisor] sleeping ${COOLDOWN_SECONDS}s before retry ==="
    sleep "$COOLDOWN_SECONDS"
  fi
done

echo "=== [supervisor] reached MAX_CYCLES=${MAX_CYCLES} with cells still incomplete or failing validation ==="
echo "=== [supervisor] running validation gate one last time to produce a final report for review ==="
python -u dataset_validate.py --dataset-version "$DATASET_VERSION" --log-path "$cycle_log"
exit 1
