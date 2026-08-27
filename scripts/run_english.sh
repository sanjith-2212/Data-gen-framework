#!/usr/bin/env bash
# The English pass: 510 audio-hours across the 77 working models, unattended.
#
# 510 rather than 500 because the operator asked for "at least 500 hours" and
# `--total-hours` is measured against everything already banked in the language.
# The smoke and coverage passes left 7 hours of English in the bucket, so 500
# would have finished at 493 hours of new audio.
#
# The loop exists because the run is expected to survive three days without
# anyone watching it. `axory run` already handles a model that dies — it is
# recorded and the next one starts — so this only catches the process itself
# going away: an OOM kill of the parent, a driver reset, a host reboot. Every
# restart resumes from the ledger, which is the whole point of that design, so
# a retry costs the partially-generated clips of one model and nothing else.
#
# It is bounded. A crash loop that reruns forever would burn three days of GPU
# and produce nothing, which is worse than stopping and saying so.
set -uo pipefail

ROOT="${ROOT:-$HOME/Framework_for_datageneration}"
HOURS="${HOURS:-510}"
LANGUAGE="${LANGUAGE:-en}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-6}"
# Long enough for a wedged GPU to be reclaimed by the driver before the next
# attempt walks into the same wall.
BACKOFF_SEC="${BACKOFF_SEC:-120}"

cd "$ROOT" || exit 1
mkdir -p logs

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "[$(stamp)] attempt $attempt/$MAX_ATTEMPTS: axory run --language $LANGUAGE --total-hours $HOURS"
  ./.venv/bin/python -m axory.cli run --language "$LANGUAGE" --total-hours "$HOURS"
  status=$?
  echo "[$(stamp)] axory run exited $status"

  if [ "$status" -eq 0 ]; then
    echo "[$(stamp)] done"
    exit 0
  fi
  # 130 is the interrupt path, which prints "rerun to resume" and means a human
  # stopped it on purpose. Restarting would be exactly the wrong response.
  if [ "$status" -eq 130 ]; then
    echo "[$(stamp)] interrupted; not restarting"
    exit 130
  fi
  if [ "$attempt" -lt "$MAX_ATTEMPTS" ]; then
    echo "[$(stamp)] restarting in ${BACKOFF_SEC}s"
    sleep "$BACKOFF_SEC"
  fi
done

echo "[$(stamp)] gave up after $MAX_ATTEMPTS attempts"
exit 1
