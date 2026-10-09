"""Periodic proof-of-life for an unattended run, pushed to the alert channel.

`axory run` alerts on a blocker and on finishing. Neither fires if the process
simply disappears — an OOM kill of the supervisor, a host reboot, a driver
reset that takes the whole tree down. Over a three-day pass that failure mode
is indistinguishable, from the operator's side, from "still working": silence
either way. This closes that gap by making silence itself the signal. A message
every twelve hours means no message is a problem.

Runs as a separate process on purpose. Folding it into `axory run` would mean
restarting the run to get it, and a watchdog that dies with the thing it
watches is not a watchdog.

The ledger is opened read-only through a URI connection rather than through
`axory.ledger.Ledger`, whose constructor runs its migration DDL and so takes a
write lock. Idempotent, but there is no reason for a monitoring script to take
any lock at all on the database of a live three-day run.

Run:  ./.venv/bin/python scripts/heartbeat.py --language en --target 510
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from axory import alerts                      # noqa: E402
from axory.config import settings             # noqa: E402

# What counts as "the run is still there" in /proc, matched as substrings of the
# raw cmdline. The supervisor is in the list as well as the run itself: it sleeps
# two minutes between restart attempts, and during that window the run process
# genuinely is gone without anything being wrong.
RUN_MARKERS = ("axory.cli run", "run_english.sh", "run_hindi.sh")


def run_alive(markers: tuple[str, ...] = RUN_MARKERS) -> bool:
    """Is a generation process still on this host?

    Walks /proc rather than shelling out to pgrep, which matches its own shell
    wrapper and would report the run alive forever.
    """
    me = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", "replace"
            )
        except (OSError, PermissionError):
            continue
        if any(marker in cmdline for marker in markers):
            return True
    return False


def banked_hours(language: str) -> tuple[float, int]:
    """Accepted audio hours and clip count for a language, read-only."""
    uri = f"file:{settings.ledger_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    try:
        sql = (
            "SELECT COALESCE(SUM(duration_sec), 0), COUNT(*) FROM clips "
            "WHERE status IN ('validated', 'uploaded')"
        )
        params: tuple = ()
        if language:
            sql += " AND language=?"
            params = (language,)
        seconds, clips = conn.execute(sql, params).fetchone()
    finally:
        conn.close()
    return float(seconds) / 3600.0, int(clips)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="en")
    parser.add_argument("--target", type=float, default=510.0)
    parser.add_argument("--every-hours", type=float, default=12.0)
    parser.add_argument("--label", default="English pass")
    parser.add_argument("--resume-hint", default="./scripts/run_english.sh")
    # Not every gap in /proc is a dead run: the supervisor sleeps 120s between
    # restart attempts, and a heartbeat landing in that window would cry wolf.
    parser.add_argument("--confirm-checks", type=int, default=3)
    args = parser.parse_args()

    interval = args.every_hours * 3600.0
    started, last_hours = time.time(), None
    missing = 0

    while True:
        hours, clips = banked_hours(args.language)
        alive = run_alive()
        elapsed = (time.time() - started) / 3600.0
        rate = (hours - last_hours) / args.every_hours if last_hours is not None else None
        last_hours = hours

        if hours >= args.target:
            alerts.alert(
                f"{args.label} complete — {hours:.0f} h",
                f"{hours:.1f} of {args.target:.0f} audio-hours, {clips:,} clips. "
                f"Watcher exiting.",
                priority="default", force=True,
            )
            return 0

        if not alive:
            missing += 1
            if missing >= args.confirm_checks:
                alerts.alert(
                    f"{args.label} DIED",
                    f"No generation process for {missing} checks. Stopped at "
                    f"{hours:.1f} of {args.target:.0f} h ({clips:,} clips). "
                    f"Resume with: {args.resume_hint}",
                    priority="urgent", force=True,
                )
                # Keep watching rather than exiting: a watchdog may bring the
                # run back, and the next progress message says so.
                missing = 0
                time.sleep(interval)
                continue
            # Check again shortly rather than sleeping the full interval: if it
            # really is down, twelve hours of silence is the thing being fixed.
            time.sleep(120)
            continue

        missing = 0
        eta = ""
        if rate and rate > 0:
            eta = f", ~{(args.target - hours) / rate:.0f} h left at the current rate"
        alerts.alert(
            f"{args.label}: {hours:.0f}/{args.target:.0f} h",
            f"{hours:.1f} audio-hours, {clips:,} clips, {elapsed:.0f} h in{eta}.",
            priority="low", force=True,
        )
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
