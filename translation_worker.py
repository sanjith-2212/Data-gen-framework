"""Standalone background process: continuously backfills missing
cross-language translations of 'normal' transcripts, running in parallel
with the TTS synthesis workers rather than blocking on them.

jarvis_orchestrator.py's per-cell generation step (_generate_transcripts_until_ready)
already tries a translation backfill, but only reactively and only sized to
cover whichever single language/cell it happens to be processing right now —
a language that isn't the current cell can sit missing translations
indefinitely. This process instead loops over every language continuously,
draining the whole cross-language backlog in the background the entire time
the pipeline runs, so by the time the main loop reaches a given language's
cell, much of its shortfall may already be gone.

Both this script and the orchestrator's reactive path call the exact same
function (transcript_translate.find_and_translate_missing_concepts) for the
actual gap-finding + translation, so "missing" can never mean something
different depending on which caller asks — see that function's docstring.

Usage:
  python translation_worker.py --db-path ./pipeline.db
  python translation_worker.py --languages en,es,ru --batch-size 10 --poll-interval 15

Global variables:
    DEFAULT_LANGUAGES: All 20 languages this pipeline generates in, imported
        from transcript_translate.LANGUAGE_NAMES so this can never list a
        language the rest of the system doesn't also know about.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import time

from dotenv import load_dotenv

load_dotenv()

import registry as reg
from transcript_translate import LANGUAGE_NAMES, find_and_translate_missing_concepts

DEFAULT_LANGUAGES = list(LANGUAGE_NAMES.keys())


def run_forever(
    languages: list[str], batch_size: int, poll_interval: int, db_path: str
) -> None:
    reg.init_db(db_path)
    print(
        f"[translation_worker] starting — languages={languages} "
        f"batch_size={batch_size} poll_interval={poll_interval}s db_path={db_path}"
    )
    while True:
        total = 0
        for language_code in languages:
            language = LANGUAGE_NAMES.get(language_code, language_code)
            try:
                n = find_and_translate_missing_concepts(
                    language, language_code, batch_size, db_path=db_path
                )
            except Exception as exc:
                # A single language's LLM call failing (rate limit, transient
                # API error) must never take the whole background process
                # down — there are 19 other languages worth continuing to.
                print(f"[translation_worker] {language_code}: error ({exc}), continuing")
                n = 0
            if n:
                print(f"[translation_worker] {language_code}: translated {n} concept(s)")
            total += n
        if total == 0:
            # Nothing to do anywhere this pass — back off instead of hammering
            # the database and the LLM API in a tight empty loop.
            time.sleep(poll_interval)
        # else: loop again immediately — a pass that found work likely means
        # there's a real backlog worth draining before the next brand-new
        # concept gets minted elsewhere and adds to it.


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Continuously backfill cross-language transcript translations "
        "in the background, in parallel with the TTS synthesis workers."
    )
    p.add_argument("--languages", default=",".join(DEFAULT_LANGUAGES))
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--poll-interval", type=int, default=30)
    p.add_argument("--db-path", default=reg.DB_PATH)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    languages = [c.strip() for c in args.languages.split(",") if c.strip()]
    run_forever(languages, args.batch_size, args.poll_interval, args.db_path)
