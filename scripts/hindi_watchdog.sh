#!/usr/bin/env bash
# Outer watchdog for the Hindi run: keeps every lane supervisor and the ntfy
# heartbeat alive until all lanes have written their `.done` marker.
#
#   setsid nohup scripts/hindi_watchdog.sh >/dev/null 2>&1 &
#
# Lanes are read from work/hindi/lanes/lanes.txt, one per line:
#   <lane> <total_hours> <model> [<model> ...]
#
# There is no cron or systemd on this host, so this loop is the last line of
# defence: if a lane supervisor is killed (OOM killer, a stray `pkill`), it is
# relaunched within a minute and resumes from the ledger. It also restarts the
# heartbeat, which posts progress to ntfy every few hours. Started with setsid
# so it is detached from any terminal or tmux pane that might close.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export AXORY_PROFILE=hindi PYTHONPATH="$ROOT"
STATE="$ROOT/work/hindi/lanes"
LANES="$STATE/lanes.txt"
LOG="logs/hindi/watchdog.out"
mkdir -p "$STATE" logs/hindi
echo $$ > "$STATE/watchdog.pid"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
running() { pgrep -f -- "$1" >/dev/null 2>&1; }

TARGET="$(awk '{s+=$2} END {print s}' "$LANES")"
while true; do
  all_done=1
  while read -r lane hours models; do
    [ -z "$lane" ] && continue
    [ -f "$STATE/$lane.done" ] && continue
    all_done=0
    if ! running "run_hindi.sh $lane "; then
      echo "[$(stamp)] starting lane $lane" >> "$LOG"
      # shellcheck disable=SC2086
      setsid nohup scripts/run_hindi.sh "$lane" "$hours" $models >/dev/null 2>&1 < /dev/null &
    fi
  done < "$LANES"

  if ! running "scripts/heartbeat.py"; then
    setsid nohup .venv/bin/python scripts/heartbeat.py --language hi --target "$TARGET" \
      --every-hours 3 --label "Hindi run" --resume-hint "scripts/hindi_watchdog.sh" \
      >> logs/hindi/heartbeat.out 2>&1 < /dev/null &
  fi

  if [ "$all_done" -eq 1 ]; then
    echo "[$(stamp)] all lanes complete; watchdog exiting" >> "$LOG"
    pkill -f "scripts/heartbeat.py" || true
    exit 0
  fi
  sleep 60
done
