"""One-time cleanup: single-word samples that already passed validation before
SINGLE_WORD_MAX_DURATION_SEC existed, but run far longer than a real spoken
word ever should (observed: an 11.7s "no", vs. 0.5-2.3s for real single words
in the same batch). Non-destructive — S3 objects stay in place, only status
changes so this data is correctly excluded from the training-ready set and
never gets backfilled to more models via reconciliation (which reads
jobs.status='succeeded' directly, not samples.validation_status).
"""
import sqlite3
import sys

db = sys.argv[1] if len(sys.argv) > 1 else "pipeline.db"
threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
dry_run = "--apply" not in sys.argv

con = sqlite3.connect(db)
con.row_factory = sqlite3.Row

rows = con.execute(
    """
    SELECT s.job_id, s.sample_id, s.duration, t.text, s.source_id
    FROM samples s JOIN transcripts t ON s.transcript_id = t.transcript_id
    WHERE t.utterance_kind='single' AND s.validation_status='passed' AND s.duration > ?
    """,
    (threshold,),
).fetchall()

print(f"outlier-duration single-word samples (> {threshold}s): {len(rows)}")
for r in rows:
    print(f"  {r['sample_id']} dur={r['duration']:.2f}s text={r['text']!r} source={r['source_id']}")

if dry_run:
    print("DRY RUN — pass --apply to actually make the changes")
    sys.exit(0)

reason_tpl = "duration {:.3f}s exceeds single-word maximum {}s (SINGLE_WORD_MAX_DURATION_SEC, added retroactively)"

for r in rows:
    reason = reason_tpl.format(r["duration"], threshold)
    con.execute(
        "UPDATE jobs SET status='quarantined', error_reason=?, error_class='permanent' WHERE job_id=?",
        (reason, r["job_id"]),
    )
    con.execute(
        "UPDATE samples SET validation_status='failed', validation_failure_reason=? WHERE job_id=?",
        (reason, r["job_id"]),
    )
con.commit()
print(f"quarantined {len(rows)} jobs + marked their samples validation_status=failed")
