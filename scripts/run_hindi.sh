#!/usr/bin/env bash
# Supervisor for one lane of the Hindi run: keeps `axory run` going until its
# models reach their hours, through any number of crashes.
#
#   scripts/run_hindi.sh <lane> <total_hours> <model> [<model> ...]
#
# A lane is a subset of models run by one process; two lanes run side by side
# (GPU-heavy models in one, CPU/light models in the other) so the GPU is not
# idle while a CPU-bound model generates. `--total-hours` is split across the
# lane's models in proportion to the frozen plan, so the lane total is passed
# rather than per-model figures.
#
# Recovery: every restart resumes from the SQLite ledger (`axory run` is
# idempotent — finished models are skipped, a half-done model continues at the
# last uploaded clip). Unlike run_english.sh this never gives up: a run that
# keeps crashing backs off up to 15 minutes between attempts and keeps alerting,
# because on an unattended box "stopped and said so" still means no data. The
# only clean exits are success (exit 0, marker written) and a deliberate
# interrupt (exit 130). `scripts/hindi_watchdog.sh` restarts this script itself
# if it ever dies.
set -uo pipefail

LANE="$1"; HOURS="$2"; shift 2
MODELS=("$@")
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export AXORY_PROFILE=hindi PYTHONPATH="$ROOT" AXORY_MPS_KEEP=1
STATE="$ROOT/work/hindi/lanes"
mkdir -p "$STATE" logs/hindi
DONE="$STATE/$LANE.done"
LOG="logs/hindi/lane-$LANE.out"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
notify() {  # title, body, priority
  .venv/bin/python - "$1" "$2" "$3" <<'EOF' >/dev/null 2>&1 || true
import sys
from axory import alerts
alerts.alert(sys.argv[1], sys.argv[2][:3500], priority=sys.argv[3], force=True)
EOF
}
banked() {  # accepted audio-hours in the ledger, read-only
  .venv/bin/python - <<'EOF' 2>/dev/null || echo 0
import sqlite3
from axory.config import settings
c = sqlite3.connect(f"file:{settings.ledger_path}?mode=ro", uri=True, timeout=30)
print(round((c.execute("SELECT COALESCE(SUM(duration_sec),0) FROM clips WHERE status IN ('validated','uploaded')").fetchone()[0]) / 3600, 2))
EOF
}

[ -f "$DONE" ] && { echo "[$(stamp)] lane $LANE already complete"; exit 0; }

attempt=0
backoff=60
last_banked="$(banked)"
quiet_crashes=0
while true; do
  attempt=$((attempt + 1))
  echo "[$(stamp)] lane $LANE attempt $attempt: axory run --language hi --total-hours $HOURS (${#MODELS[@]} models)" | tee -a "$LOG"
  ./.venv/bin/python -m axory.cli run --language hi --total-hours "$HOURS" --only "${MODELS[@]}" >>"$LOG" 2>&1
  status=$?
  echo "[$(stamp)] lane $LANE exited $status" | tee -a "$LOG"

  if [ "$status" -eq 0 ]; then
    touch "$DONE"
    notify "Hindi lane $LANE finished" "Lane $LANE reached its $HOURS h target. Total banked: $(banked) h." default
    exit 0
  fi
  if [ "$status" -eq 130 ]; then
    echo "[$(stamp)] interrupted on purpose; not restarting" | tee -a "$LOG"
    exit 130
  fi

  now_banked="$(banked)"
  if [ "$now_banked" != "$last_banked" ]; then
    backoff=60; quiet_crashes=0           # it was making progress: retry quickly
  else
    quiet_crashes=$((quiet_crashes + 1))
    backoff=$(( backoff * 2 > 900 ? 900 : backoff * 2 ))
  fi
  last_banked="$now_banked"
  # Alert on the first crash and then on every 5th crash without progress, so a
  # crash loop is reported without turning the phone into a pager.
  if [ "$quiet_crashes" -le 1 ] || [ $((quiet_crashes % 5)) -eq 0 ]; then
    notify "Hindi lane $LANE crashed (exit $status)" \
      "Attempt $attempt. Banked $now_banked h. Restarting in ${backoff}s. Last log lines: $(tail -n 8 "$LOG" | cut -c1-200)" high
  fi
  sleep "$backoff"
done
