"""The rules that decide what gets generated, and when generation stops.

Four of the operator's requirements live entirely in this layer, and none of
them can be checked by reading the code:

  * stop *on* the target, not past it (rule 11) — the expensive one to get wrong
  * a crash resumes where it left off, without respeaking anything (rule i)
  * failures go to `_rejected/` with a reason, never to /dev/null (rule 12)
  * a gated repo is deferred and retried, not written off (rule 14)

S3 is stubbed at the `s3io` boundary so the whole path above it — ledger,
metadata, upload queue, deletion of staged files — runs for real. The model is
the selftest backend, so a whole test finishes in seconds instead of loading
fifteen gigabytes of weights to prove something about arithmetic.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from axory import generate, s3io
from axory.plan import AllocationRow, ModelPlan, Slice
from axory.uploader import MetadataWriter, Uploader

pytestmark = pytest.mark.slow

_WORDS_PER_LINE = 12
_SECONDS_PER_CLIP = _WORDS_PER_LINE / 2.5   # what SineBackend will produce


class FakeS3:
    """An in-memory stand-in for the one prefix we are allowed to write to."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def install(self, monkeypatch) -> None:
        def put_file(path, key, extra=None):
            data = Path(path).read_bytes()
            self.objects[key] = data
            return len(data)

        def put_bytes(payload, key, content_type=""):
            self.objects[key] = payload
            return len(payload)

        def get_bytes(bucket, key):
            if key not in self.objects:
                raise FileNotFoundError(key)
            return self.objects[key]

        monkeypatch.setattr(s3io, "put_file", put_file)
        monkeypatch.setattr(s3io, "put_bytes", put_bytes)
        monkeypatch.setattr(s3io, "get_bytes", get_bytes)
        monkeypatch.setattr("axory.uploader.s3io.put_file", put_file)
        monkeypatch.setattr("axory.uploader.s3io.put_bytes", put_bytes)
        monkeypatch.setattr("axory.uploader.s3io.get_bytes", get_bytes)

    def keys(self, suffix: str = "") -> list[str]:
        return sorted(k for k in self.objects if k.endswith(suffix))

    def csv_rows(self, key: str) -> list[list[str]]:
        text = self.objects[key].decode("utf-8").strip().splitlines()
        return [line.split("|") for line in text[1:]]


@pytest.fixture
def fake_s3(monkeypatch) -> FakeS3:
    bucket = FakeS3()
    bucket.install(monkeypatch)
    return bucket


@pytest.fixture
def corpus(tmp_path, override_settings) -> Path:
    """A synthetic en/wikipedia pool: 400 lines of exactly 12 words each."""
    root = tmp_path / "corpus"
    (root / "en").mkdir(parents=True)
    path = root / "en" / "wikipedia.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for index in range(400):
            text = " ".join(f"word{index}x{n}" for n in range(_WORDS_PER_LINE))
            handle.write(json.dumps({
                "i": index, "w": index * _WORDS_PER_LINE, "n": float(_WORDS_PER_LINE),
                "t": text, "s": "synthetic",
            }) + "\n")
    override_settings(corpus_dir=root)
    return root


@pytest.fixture(autouse=True)
def isolated_staging(tmp_path, override_settings):
    directory = tmp_path / "staging"
    directory.mkdir()
    override_settings(staging_dir=directory)
    return directory


def _plan(name: str, hours: float, *, words: int = 4800) -> ModelPlan:
    row = AllocationRow(
        index=1, name=name, n_languages=1, voice_category="Preset",
        voice_detail="preset", diversity_score=1.0, speed=1.0, framework="none",
        target_hours=hours, gpu_hours=0.1, auto_languages=("en",), notes="",
    )
    return ModelPlan(
        row=row, languages=("en",),
        slices=[Slice(model_slug=row.slug, language="en", register="wikipedia",
                      word_start=0, word_end=words, word_count=words)],
    )


def _entry(**overrides) -> dict:
    entry = {
        "name": "selftest", "repo_id": "local/selftest", "engine": "selftest",
        "voice": "preset", "status": "ok", "force_engine": "selftest",
    }
    entry.update(overrides)
    return entry


def _run(plan, ledger, fake_s3, *, entry=None, batch_size=1, **kwargs):
    uploader = Uploader(ledger, workers=2, metadata=MetadataWriter(ledger)).start()
    try:
        runner = generate.ModelRunner(
            plan, entry or _entry(), ledger=ledger, uploader=uploader,
            instances=2, batch_size=batch_size, gpus=(0,), **kwargs,
        )
        outcome = runner.run()
    finally:
        uploader.close()
    return outcome, uploader


# ---------------------------------------------------------------------------
# Rule 11 — stop on target
# ---------------------------------------------------------------------------


def test_generation_stops_at_the_target_not_well_past_it(corpus, ledger, fake_s3):
    """The check must account for clips already in flight, not just banked ones.

    An earlier version reconciled every fourth batch and ignored the queues; a
    fast model overshot to 180% of target. Across 84 models that is not a
    rounding error, it is hundreds of wasted GPU-hours.
    """
    target_hours = (20 * _SECONDS_PER_CLIP) / 3600.0
    outcome, _ = _run(_plan("TargetStop", target_hours), ledger, fake_s3)

    ratio = outcome.hours_done / target_hours
    assert 0.9 <= ratio <= 1.25, f"produced {ratio:.0%} of target"


def test_a_model_already_at_target_does_no_work_at_all(corpus, ledger, fake_s3):
    target_hours = (10 * _SECONDS_PER_CLIP) / 3600.0
    plan = _plan("Twice", target_hours)

    first, _ = _run(plan, ledger, fake_s3)
    assert first.clips_ok > 0

    second, uploader = _run(plan, ledger, fake_s3)
    assert second.status == generate.MODEL_DONE
    assert second.clips_ok == 0, "a finished model must not respeak anything"
    assert uploader.uploaded == 0


def test_the_clip_cap_is_honoured_for_smoke_runs(corpus, ledger, fake_s3):
    outcome, _ = _run(_plan("Capped", 100.0), ledger, fake_s3, max_clips=6)
    assert 0 < outcome.clips_ok <= 8   # the batch in flight may finish


@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_a_cap_equal_to_the_batch_size_still_produces_that_batch(
    corpus, ledger, fake_s3, batch_size
):
    """The cap must not eat the batch that reached it.

    `axory smoke` sets `max_clips = instances * batch` — so for anything that
    settles on one instance the cap *is* the batch size. The check used to run
    before the batch was submitted and after its clips had been planned, so the
    first full batch tripped it and was dropped: Piper, piper-plus, SpeechT5 and
    Maya1 all reported "produced no clips" for models that had just probed
    clean, and Dia produced exactly half its cap.
    """
    outcome, _ = _run(
        _plan(f"CapEqBatch{batch_size}", 100.0), ledger, fake_s3,
        batch_size=batch_size, max_clips=batch_size,
    )
    assert outcome.clips_ok == batch_size


# ---------------------------------------------------------------------------
# Rule i — resume
# ---------------------------------------------------------------------------


def test_resuming_continues_the_word_cursor_instead_of_restarting(corpus, ledger, fake_s3):
    """Two half-runs must cover different text, not the same text twice."""
    plan_a = _plan("Resume", (8 * _SECONDS_PER_CLIP) / 3600.0)
    first, _ = _run(plan_a, ledger, fake_s3)

    plan_b = _plan("Resume", (16 * _SECONDS_PER_CLIP) / 3600.0)
    second, _ = _run(plan_b, ledger, fake_s3)

    assert second.clips_ok > 0, "the resumed run must make new progress"
    spoken = [
        row["text"] for row in ledger.query(
            "SELECT text FROM clips WHERE model_slug='Resume'"
        )
    ]
    assert len(spoken) == len(set(spoken)), "a resume respoke text already covered"


def test_the_same_text_is_never_spoken_twice_by_one_model(corpus, ledger, fake_s3):
    _run(_plan("Dedup", (12 * _SECONDS_PER_CLIP) / 3600.0), ledger, fake_s3)
    rows = ledger.query(
        "SELECT COUNT(*) n, COUNT(DISTINCT text) d FROM clips WHERE model_slug='Dedup'"
    )
    assert rows[0]["n"] == rows[0]["d"]


# ---------------------------------------------------------------------------
# Rule 12 — rejects are kept, with a reason
# ---------------------------------------------------------------------------


def test_unusable_audio_is_uploaded_to_rejected_with_its_reason(corpus, ledger, fake_s3):
    """Silence is audio that exists but is not speech: keep it, label it."""
    entry = _entry(spec_overrides={"silent_every": 3})
    outcome, _ = _run(
        _plan("RejectAudio", (18 * _SECONDS_PER_CLIP) / 3600.0), ledger, fake_s3,
        entry=entry,
    )

    assert outcome.clips_rejected > 0
    flacs = [k for k in fake_s3.keys(".flac") if "/_rejected/" in k]
    assert len(flacs) == outcome.clips_rejected
    assert all(k.startswith("fake/v1/_rejected/en/RejectAudio/") for k in flacs)

    meta = "fake/v1/_rejected/en/RejectAudio/metadata.csv"
    rows = fake_s3.csv_rows(meta)
    assert len(rows) == outcome.clips_rejected
    for row in rows:
        assert row[-2] == "silent", row
        assert row[0].startswith("./fake/v1/_rejected/")


def test_a_clip_with_no_audio_still_gets_a_row_explaining_why(corpus, ledger, fake_s3):
    """A synthesis error produces no file, but must not vanish from the record."""
    entry = _entry(spec_overrides={"fail_every": 2})
    outcome, _ = _run(
        _plan("RejectFail", (12 * _SECONDS_PER_CLIP) / 3600.0), ledger, fake_s3,
        entry=entry,
    )

    assert outcome.clips_failed > 0
    rows = fake_s3.csv_rows("fake/v1/_rejected/en/RejectFail/metadata.csv")
    assert len(rows) == outcome.clips_failed
    for row in rows:
        assert row[0] == "-", "there is no file, so there must be no path"
        assert row[-1], "every failure needs a detail, not just a code"


def test_accepted_and_rejected_clips_never_share_a_prefix(corpus, ledger, fake_s3):
    entry = _entry(spec_overrides={"silent_every": 4})
    _run(_plan("Split", (16 * _SECONDS_PER_CLIP) / 3600.0), ledger, fake_s3, entry=entry)

    good = [k for k in fake_s3.keys(".flac") if "/_rejected/" not in k]
    bad = [k for k in fake_s3.keys(".flac") if "/_rejected/" in k]
    assert good and bad
    assert all(k.startswith("fake/v1/en/Split/") for k in good)


# ---------------------------------------------------------------------------
# Layout, cleanup, and rule 14
# ---------------------------------------------------------------------------


def test_clips_land_in_the_language_then_model_tree_the_operator_asked_for(
    corpus, ledger, fake_s3
):
    _run(_plan("Layout", (6 * _SECONDS_PER_CLIP) / 3600.0), ledger, fake_s3)
    flacs = fake_s3.keys(".flac")
    assert flacs
    assert all(k.startswith("fake/v1/en/Layout/") for k in flacs)
    assert "fake/v1/en/Layout/metadata.csv" in fake_s3.objects


def test_staging_is_empty_when_a_model_finishes(corpus, ledger, fake_s3, isolated_staging):
    """250 GB of disk against 590 GB of output: nothing may be left behind.

    `_meta/` is exempt — those CSVs are the resume journal, kilobytes in total,
    and are deliberately kept until the run ends.
    """
    _run(_plan("Cleanup", (10 * _SECONDS_PER_CLIP) / 3600.0), ledger, fake_s3)
    leftovers = [
        p for p in isolated_staging.rglob("*")
        if p.is_file() and "_meta" not in p.parts
    ]
    assert leftovers == []


def test_a_gated_model_is_marked_blocked_so_it_can_be_retried(corpus, ledger, fake_s3):
    """Rule 14: no access yet is a deferral, not a verdict on the model."""
    entry = _entry(spec_overrides={"load_error": "gated"})
    outcome, _ = _run(_plan("Gated", 1.0), ledger, fake_s3, entry=entry)

    assert outcome.status == generate.MODEL_BLOCKED
    assert "gated" in outcome.reason.lower()


def test_a_model_whose_weights_are_missing_is_skipped_not_blocked(corpus, ledger, fake_s3):
    """Rule 8: an unloadable model is reported and left behind, not retried."""
    entry = _entry(spec_overrides={"load_error": "no weights on the Hub"})
    outcome, _ = _run(_plan("Missing", 1.0), ledger, fake_s3, entry=entry)

    assert outcome.status == generate.MODEL_SKIPPED
    assert outcome.reason


def test_a_missing_corpus_pool_is_recorded_rather_than_crashing(
    ledger, fake_s3, tmp_path, override_settings
):
    override_settings(corpus_dir=tmp_path / "empty")
    outcome, _ = _run(_plan("NoPool", 1.0), ledger, fake_s3)
    assert outcome.clips_ok == 0
    assert outcome.status == generate.MODEL_SKIPPED


def test_the_generation_spec_carries_needs_ref_text_into_the_worker(
    corpus, ledger, fake_s3, monkeypatch
):
    """The worker picks its own load-time probe clip, so the flag has to travel.

    `SolverBackend._export_probe_voice` runs inside the worker and reads
    `spec["needs_ref_text"]` to decide whether the probe reference must carry a
    transcript. `generate.ModelRunner.run` built the spec without it, so it
    defaulted to False and eleven prompt-continuation cloners — MaskGCT,
    ZipVoice, LEMAS, SoulX, LuxTTS, VALL-E X, SILMA, GLM-TTS and both
    Step-Audio rows among them — probed with an untranscribed clip, raised, and
    were recorded as unresolvable after having probed clean moments earlier.
    """
    from axory.runners import registry

    seen: list[dict] = []
    real = registry.make_spec

    def spy(**kwargs):
        spec = real(**kwargs)
        seen.append(spec)
        return spec

    monkeypatch.setattr(registry, "make_spec", spy)
    entry = _entry(voice="clone", needs_ref_text=True)
    _run(_plan("RefText", 0.01), ledger, fake_s3, entry=entry)

    assert seen, "the runner never built a spec"
    assert seen[0]["needs_ref_text"] is True
