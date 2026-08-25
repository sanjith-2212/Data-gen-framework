"""The properties that make the dataset trustworthy, checked directly.

These are not unit tests of convenience. Each one corresponds to a promise the
dataset makes to whoever trains on it: no two models spoke the same text, no
clip is longer than the operator asked for, the metadata matches the reference
format exactly, and nothing can be written outside the one prefix we were given.
A regression in any of them is not a bug to fix later — it is a corrupt dataset.
"""
from __future__ import annotations

import csv
import io

import numpy as np
import pytest

from axory import audio, s3io
from axory.config import settings
from axory.plan import build_plans, load_allocation, verify_no_overlap, words_needed
from axory.transcripts.pools import _target_words
from axory.transcripts.segment import count_words, segment
from axory.uploader import META_COLUMNS, REJECT_COLUMNS, ClipRecord


# ---------------------------------------------------------------------------
# Text allocation
# ---------------------------------------------------------------------------


def test_no_two_models_share_a_word_range():
    """The non-overlap guarantee is structural; assert it on the real workbook."""
    from axory.catalog.resolve import documented_languages

    plans = build_plans(load_allocation(), documented_languages=documented_languages())
    assert verify_no_overlap(plans) == []


def test_word_budget_matches_the_sheets_hours():
    plans = build_plans(load_allocation())
    for plan in plans:
        assert plan.total_words == pytest.approx(
            words_needed(plan.target_hours), rel=0.02
        ), plan.slug


def test_slices_are_half_open_and_contiguous_per_pool():
    """Ranges must abut, not overlap: [a,b) then [b,c), never [a,b] then [b,c]."""
    plans = build_plans(load_allocation())
    ends: dict[tuple[str, str], int] = {}
    for plan in plans:
        for piece in plan.slices:
            key = (piece.language, piece.register)
            assert piece.word_start >= ends.get(key, 0), f"{plan.slug} {key}"
            assert piece.word_end > piece.word_start
            ends[key] = piece.word_end


# ---------------------------------------------------------------------------
# Clip length
# ---------------------------------------------------------------------------

_LONG_ENGLISH = (
    "The history of the region is long and complicated, and scholars continue "
    "to disagree about the sequence of events. Some argue that the settlement "
    "predates the arrival of the first traders by several centuries. Others "
    "point to the archaeological record, which is sparse but suggestive. What "
    "is not in dispute is that the valley was inhabited continuously from at "
    "least the fourth century onward, and that its inhabitants traded widely."
)


def _cut(text: str, language: str, register: str = "wikipedia"):
    """Segment exactly the way the pool builder does — same target and ceiling."""
    target, ceiling = _target_words(language, register)
    return list(segment(text, language, target_words=target, max_words=ceiling))


def _seconds(words: float) -> float:
    return words / (settings.words_per_minute / 60.0)


@pytest.mark.parametrize("language", ["en", "hi", "zh", "ja", "ta"])
def test_no_utterance_exceeds_the_eleven_second_ceiling(language):
    """The operator set 5 s average and 11 s maximum; the ceiling is hard."""
    text = _LONG_ENGLISH if language == "en" else _SAMPLES[language]
    utterances = _cut(text, language)
    assert utterances, f"nothing segmented for {language}"
    for utterance in utterances:
        assert _seconds(utterance.words) <= settings.max_clip_sec + 0.01


@pytest.mark.parametrize("language", ["en", "hi", "zh", "ja", "ta"])
def test_average_utterance_is_near_the_five_second_target(language):
    text = _LONG_ENGLISH if language == "en" else _SAMPLES[language]
    utterances = _cut(text, language)
    mean = _seconds(sum(u.words for u in utterances) / len(utterances))
    assert 2.5 <= mean <= settings.max_clip_sec


def test_no_stub_utterances():
    """Two-word fragments are not speech; they used to leak out of the packer."""
    from axory.transcripts.segment import MIN_WORDS

    for language in ("en", "zh"):
        text = _LONG_ENGLISH if language == "en" else _SAMPLES["zh"]
        for utterance in _cut(text, language):
            assert utterance.words >= MIN_WORDS


def test_a_run_with_no_punctuation_is_still_cut_to_the_ceiling():
    """Some corpora ship whole paragraphs with no terminator at all."""
    runon = " ".join(["word"] * 400)
    utterances = _cut(runon, "en")
    assert len(utterances) > 10
    for utterance in utterances:
        assert _seconds(utterance.words) <= settings.max_clip_sec + 0.01


_SAMPLES = {
    "hi": "यह एक लंबा वाक्य है जो कई शब्दों से बना है। " * 6,
    "zh": "这是一个很长的句子，它由许多不同的词语组成，用来测试分段功能。" * 6,
    "ja": "これは多くの単語で構成された長い文であり、分割の動作を確認するために使われます。" * 6,
    "ta": "இது பல சொற்களால் ஆன ஒரு நீண்ட வாக்கியம், பிரிவினை சோதிக்கப் பயன்படுகிறது. " * 6,
}


def test_script_filter_rejects_wrong_script():
    """A Tamil pool containing English is a silently mislabelled dataset."""
    assert _cut(_LONG_ENGLISH, "ta") == []
    assert _cut(_SAMPLES["ta"], "en") == []


def test_panjabi_instructional_reads_the_field_that_is_actually_panjabi():
    """Aya's `pa` prompts are English; only the answers are in Panjabi.

    The script filter caught that, so `pa/instructional` was thin rather than
    wrong — a few dozen rows out of a whole split. A 40-language audit found
    this is the only split where `inputs` is 0% in-script, so the override is
    exactly one language wide: taking `targets` everywhere would swap prose for
    terse numbered answer lists in the other 39.
    """
    from axory.transcripts.sources import AYA_TARGETS_LANGUAGES, _aya

    assert _aya("pa").text_fields == ("targets",)
    assert _aya("hi").text_fields == ("inputs",)
    assert AYA_TARGETS_LANGUAGES == {"pa"}


def test_cjk_word_counting_uses_characters_not_spaces():
    assert count_words("这是一个句子", "zh") == pytest.approx(3.0, abs=0.5)
    assert count_words("this is a sentence", "en") == 4.0


# ---------------------------------------------------------------------------
# Audio validation
# ---------------------------------------------------------------------------


def _tone(seconds: float, rate: int = 24000, amplitude: float = 1.0) -> np.ndarray:
    """A tone with a speech-like envelope, so it passes the dynamic-range check.

    A bare sine has a peak-to-RMS ratio of 3 dB, which `audio.validate` rightly
    rejects as a test signal rather than speech.
    """
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    envelope = np.exp(-t / max(0.5, seconds)) * (1.0 - np.exp(-t * 40.0))
    wave = 0.45 * np.sin(2 * np.pi * 180.0 * t) + 0.18 * np.sin(2 * np.pi * 360.0 * t)
    return (amplitude * wave * envelope).astype(np.float32)


def test_good_audio_passes():
    assert audio.validate(_tone(5.0), 24000).ok


@pytest.mark.parametrize(
    "samples, rate, reason",
    [
        (np.zeros(24000, dtype=np.float32), 24000, audio.REJECT_SILENT),
        (np.full(24000, np.nan, dtype=np.float32), 24000, audio.REJECT_NONFINITE),
        (np.array([], dtype=np.float32), 24000, audio.REJECT_EMPTY),
        (_tone(0.2), 24000, audio.REJECT_TOO_SHORT),
        (_tone(30.0), 24000, audio.REJECT_TOO_LONG),
        (_tone(5.0), 100, audio.REJECT_BAD_RATE),
    ],
)
def test_bad_audio_is_rejected_with_the_right_reason(samples, rate, reason):
    verdict = audio.validate(samples, rate)
    assert not verdict.ok
    assert verdict.reason == reason


_SENTENCE = "Scientists announced the discovery of a new species of deep sea coral."


def test_a_clip_that_matches_its_text_passes():
    # 12 words at 150 wpm is 4.8 s; models land either side of that.
    assert audio.validate(_tone(4.7), 24000, text=_SENTENCE).ok
    assert audio.validate(_tone(7.5), 24000, text=_SENTENCE).ok


def test_a_clip_that_says_more_than_its_text_is_rejected():
    """The failure that motivated the check.

    Step-Audio-TTS-3B reads its sentence and then keeps talking — 11.6 s of
    audio for 4.8 s of text, the surplus being the word "assistant" over and
    over. Every waveform test passes it; only the transcript catches it.
    """
    verdict = audio.validate(_tone(11.6), 24000, text=_SENTENCE)
    assert not verdict.ok
    assert verdict.reason == audio.REJECT_OVERRUN
    assert "expected=4.80s" in verdict.detail


def test_a_clip_that_stops_early_is_rejected():
    verdict = audio.validate(_tone(2.0), 24000, text=_SENTENCE)
    assert not verdict.ok
    assert verdict.reason == audio.REJECT_TRUNCATED


def test_a_short_text_is_never_called_truncated():
    """"Hello there." has no length to lose, so brevity is not evidence."""
    assert audio.validate(_tone(1.2), 24000, text="Hello there.").ok


def test_without_the_text_no_length_judgement_is_made():
    assert audio.validate(_tone(11.6), 24000).ok


def test_expected_duration_counts_cjk_by_character():
    """A word count would score a Chinese sentence as one word and pass anything."""
    chinese = "今天天气非常好，我们一起出去走走吧。"
    assert audio.expected_speech_sec(chinese) == pytest.approx(3.52)
    # Mixed scripts are charged additively, not at whichever rate dominates.
    assert audio.expected_speech_sec("今天 hello") == pytest.approx(2 * 0.22 + 0.40)
    # Bare punctuation is not a word.
    assert audio.expected_speech_sec("--- ...") == 0.0


def test_clipped_audio_is_rejected():
    samples = np.clip(_tone(5.0, amplitude=12.0), -1.0, 1.0)
    verdict = audio.validate(samples, 24000)
    assert not verdict.ok
    assert verdict.reason == audio.REJECT_CLIPPED


def test_a_padded_reference_clip_is_trimmed_and_the_trim_is_idempotent(tmp_path):
    """Silence on a reference is not cosmetic — it is part of the example.

    A cloning model conditioned on a clip that spends 2.8 of its 7.8 seconds
    saying nothing reproduces the pauses and then runs on; Step-Audio-TTS-3B
    turned a 17-word sentence into 24 s of audio with a 12.5 s hole in it.
    """
    import soundfile as sf

    from axory import refspeakers

    rate = 24000
    speech = _tone(4.0, rate=rate)
    padded = np.concatenate([
        np.zeros(int(1.5 * rate), dtype=np.float32),
        speech,
        np.zeros(int(2.0 * rate), dtype=np.float32),
    ])
    path = tmp_path / "ref.wav"
    sf.write(str(path), padded, rate, subtype="PCM_16")

    trimmed = refspeakers.trim_silence(path)
    assert 4.0 <= trimmed <= 4.4, trimmed          # speech plus the 60 ms margins
    assert sf.info(str(path)).samplerate == rate   # rate and format survive

    # Idempotent, because it runs on every fetch and most clips are already done.
    assert refspeakers.trim_silence(path) == pytest.approx(trimmed, abs=1e-6)


def test_a_reference_that_cannot_be_read_is_left_alone(tmp_path):
    """Trimming is an improvement, not a precondition; it never raises."""
    from axory import refspeakers

    broken = tmp_path / "not-audio.wav"
    broken.write_bytes(b"this is not a wav file")
    assert refspeakers.trim_silence(broken) == 0.0
    assert broken.read_bytes() == b"this is not a wav file"


def test_flac_roundtrip_preserves_duration_and_rate(tmp_path):
    samples = _tone(4.0)
    path = tmp_path / "clip.flac"
    size = audio.write_flac(samples, 24000, path)
    assert size > 0 and path.is_file()
    read_back, rate = audio.read_audio(path)
    assert rate == 24000
    assert len(read_back) == pytest.approx(len(samples), rel=0.001)


def test_partial_writes_are_never_left_behind(tmp_path):
    path = tmp_path / "clip.flac"
    audio.write_flac(_tone(2.0), 24000, path)
    assert list(tmp_path.glob("*.part")) == []


# ---------------------------------------------------------------------------
# Metadata format
# ---------------------------------------------------------------------------

# Copied from s3://mlaad-audio-dataset-.../fake/*/meta.csv. Ten columns; there
# is no speaker_similarity column in the reference format.
REFERENCE_HEADER = (
    "path|original_file|language|is_original_language|duration|training_data|"
    "model_name|architecture|transcript|reference_speaker"
)


def test_metadata_columns_match_the_reference_bucket_exactly():
    assert "|".join(META_COLUMNS) == REFERENCE_HEADER


def test_rejected_metadata_adds_only_the_reason_columns():
    assert REJECT_COLUMNS[: len(META_COLUMNS)] == META_COLUMNS
    assert REJECT_COLUMNS[len(META_COLUMNS):] == ("reject_reason", "reject_detail")


def _record(**overrides) -> ClipRecord:
    fields = dict(
        clip_id="c1", model_slug="Model", model_name="Model", architecture="vits",
        language="en", filename="Model_en_wikipedia_000001.flac",
        local_path=settings.staging_dir / "x.flac", duration_sec=4.25,
        transcript="hello there", reference_speaker="real:spk_12",
    )
    fields.update(overrides)
    return ClipRecord(**fields)


def test_meta_row_has_one_field_per_column():
    assert len(_record().meta_row()) == len(META_COLUMNS)
    assert len(_record(reject_reason="silent").meta_row()) == len(REJECT_COLUMNS)


def test_transcript_newlines_cannot_break_the_csv():
    row = _record(transcript="line one\nline two\r\nline three").meta_row()
    rendered = io.StringIO()
    csv.writer(rendered, delimiter="|", lineterminator="\n").writerow(row)
    assert len(rendered.getvalue().strip().splitlines()) == 1


def test_paths_land_in_the_versioned_language_model_tree():
    record = _record()
    assert record.s3_key() == "fake/v1/en/Model/Model_en_wikipedia_000001.flac"
    assert record.meta_path().startswith("./fake/v1/en/Model/")


def test_rejected_clips_go_to_a_parallel_rejected_tree():
    record = _record(reject_reason="silent")
    assert record.s3_key().startswith("fake/v1/_rejected/en/Model/")


def test_a_clip_with_no_audio_records_a_dash_not_a_fake_key():
    assert _record(filename="", reject_reason="synthesis_failed").meta_path() == "-"


# ---------------------------------------------------------------------------
# Write scope
# ---------------------------------------------------------------------------


def test_writes_outside_the_permitted_bucket_are_refused():
    with pytest.raises(s3io.ScopeViolation):
        s3io._check_write("some-other-bucket", "fake/x.flac")


def test_writes_outside_the_fake_prefix_are_refused():
    with pytest.raises(s3io.ScopeViolation):
        s3io._check_write(settings.bucket, "real/x.flac")


def test_the_reference_bucket_is_readable_but_never_writable():
    assert settings.ref_bucket in s3io.READABLE_BUCKETS
    with pytest.raises(s3io.ScopeViolation):
        s3io._check_write(settings.ref_bucket, "fake/x.flac")


def test_scope_violations_are_never_retried():
    """A retry loop around a permission error is how you get rate-limited."""
    calls = []

    def boom():
        calls.append(1)
        raise s3io.ScopeViolation("nope")

    with pytest.raises(s3io.ScopeViolation):
        s3io.with_retry(boom)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Acceleration descriptors
# ---------------------------------------------------------------------------


def _accelerated_slugs() -> set[str]:
    from axory.runners.registry import normalise_framework

    return {
        plan.slug for plan in build_plans(load_allocation())
        if normalise_framework(plan.framework) != "none"
    }


def test_every_accelerated_row_is_either_described_or_explained():
    """No silent gaps: a model the sheet wants fast either has a layout or a reason."""
    from axory.catalog import accel

    unaccounted = _accelerated_slugs() - set(accel.ACCEL) - set(accel.NO_DESCRIPTOR)
    assert not unaccounted, f"no accel descriptor and no reason: {sorted(unaccounted)}"


def test_accel_tables_do_not_describe_models_that_are_not_accelerated():
    """A stale slug here would attach a descriptor to nothing and read as coverage."""
    from axory.catalog import accel

    known = _accelerated_slugs()
    assert not set(accel.ACCEL) - known
    assert not set(accel.NO_DESCRIPTOR) - known


def test_no_slug_is_both_described_and_excused():
    from axory.catalog import accel

    assert not set(accel.ACCEL) & set(accel.NO_DESCRIPTOR)


def test_descriptors_carry_what_the_decoder_needs():
    """A descriptor missing its codec silently decodes garbage rather than failing."""
    from axory.catalog import accel

    for slug, descriptor in accel.ACCEL.items():
        for key in ("codec_repo", "sample_rate", "token_offset",
                    "codebook_size", "codebooks"):
            assert key in descriptor, f"{slug} descriptor is missing {key}"
        # The audio-token block has to fit inside the vocabulary it is carved
        # from, and the frame packing the backend implements is SNAC's.
        if descriptor.get("codec_kind") == "snac":
            assert descriptor["codebooks"] == 7


# ---------------------------------------------------------------------------
# Curated recipes and the load-time probe
# ---------------------------------------------------------------------------


def test_a_recipe_needing_its_own_venv_says_so():
    """Silence here does not degrade — it deletes the recipe.

    A curated recipe whose `PIP_PACKAGES` conflict with the shared venv gets
    installed in process by tier 1, the constraints file correctly refuses the
    downgrade, and `try_load_cached_recipe` reads that exception as a stale
    generated recipe and unlinks the file. So the flag is checked, not trusted:
    VibeVoice pins transformers 4.51 against the shared venv's 5.x.
    """
    import ast

    from axory import recipes

    source = (recipes.CURATED_DIR / "aoi-ot_VibeVoice-Large.py").read_text(
        encoding="utf-8"
    )
    declared = {
        target.id: ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id in {"ISOLATED_ENV", "PIP_PACKAGES"}
    }
    assert declared.get("ISOLATED_ENV") is True
    assert "vibevoice" in declared["PIP_PACKAGES"]


def test_the_smoke_probe_gives_cloning_models_a_reference(monkeypatch, tmp_path):
    """A zero-shot cloner probed without reference audio measures an exception.

    VibeVoice's processor accepts `voice_samples=None` and `generate()` then
    dereferences it, so a probe with no clip reports the model as broken when it
    is only being asked for something it never gets in production.
    """
    from axory import refspeakers, smoke

    clip = tmp_path / "ref.wav"
    clip.write_bytes(b"")
    monkeypatch.setattr(
        refspeakers, "fetch",
        lambda language, count=1, **kw: [
            refspeakers.ReferenceClip(language, "real", "k", clip, "spk")
        ],
    )

    cloner = {"name": "cloner", "supports_cloning": True}
    assert smoke._probe_reference(cloner, "en") == clip
    assert smoke._probe_reference({"name": "plain"}, "en") is None

    requests = smoke._probe_requests(2, "en", clip)
    assert [r.ref_audio for r in requests] == [clip, clip]


def test_the_probe_voice_is_the_reference_when_one_is_offered(monkeypatch, tmp_path):
    """The env var crosses the isolated-venv subprocess boundary; an argument would not."""
    import hf_tts_solver

    clip = tmp_path / "ref.wav"
    clip.write_bytes(b"")
    monkeypatch.setenv("AXORY_PROBE_VOICE_ID", str(clip))
    assert hf_tts_solver.probe_voice_id() == str(clip)

    # A path that no longer exists must not be handed to a recipe as a voice.
    monkeypatch.setenv("AXORY_PROBE_VOICE_ID", str(tmp_path / "gone.wav"))
    assert hf_tts_solver.probe_voice_id() == "default"

    monkeypatch.delenv("AXORY_PROBE_VOICE_ID")
    assert hf_tts_solver.probe_voice_id() == "default"


def test_an_alias_is_served_by_the_recipe_it_points_at(tmp_path):
    """One family, one file: the alias must reach the cache under its own slug.

    The solver looks a recipe up by slug and nothing else, so a checkpoint that
    shares an architecture with a curated one is invisible unless `sync` writes
    the text under both names.
    """
    from axory import recipes

    written = recipes.sync(tmp_path)
    for alias, canonical in recipes.ALIASES.items():
        assert recipes.recipe_for(alias) == recipes.recipe_for(canonical)
        alias_file = tmp_path / f"{recipes._expected_slug(alias)}.py"
        assert alias_file.is_file(), f"{alias} was not synced"
        assert alias_file.read_text(encoding="utf-8") == (
            recipes.recipe_for(canonical).read_text(encoding="utf-8")
        )
        assert recipes._expected_slug(alias) in written


def test_declaring_an_import_you_already_have_is_not_an_install(monkeypatch):
    """The regression that deleted the hand-written Dia recipe.

    `PIP_PACKAGES` is a recipe's list of imports, and Dia's honestly named
    `transformers`, `torch` and `numpy` — three protected names, all present in
    the shared venv at versions it was happy with. `ensure_pip` refused on the
    names alone, the refusal propagated out of `load_recipe_module`, and
    `try_load_cached_recipe` read it as a stale generated recipe and unlinked
    the file. A satisfied requirement must therefore be filtered out *before*
    the protection check, while an unsatisfiable pin on the same package must
    still be refused.
    """
    import hf_tts_solver

    monkeypatch.setattr(
        hf_tts_solver, "_pip_call_env",
        lambda: (_ for _ in ()).throw(AssertionError("attempted a pip install")),
    )
    monkeypatch.setattr(hf_tts_solver, "_PIP_ATTEMPTED", set())

    # Everything here is installed in the venv running the tests.
    hf_tts_solver.ensure_pip(["numpy", "soundfile"])

    # A pin the installed version cannot satisfy is still a version change, and
    # a version change to a protected package is still refused.
    with pytest.raises(RuntimeError, match="protected"):
        hf_tts_solver.ensure_pip(["numpy==1.0.0"])


def test_a_curated_recipe_survives_a_failed_load(tmp_path, monkeypatch):
    """Deleting is right for a generated recipe and wrong for a reviewed one.

    The cache is disposable by design, so `try_load_cached_recipe` unlinks
    anything it cannot load. That is correct until the file is hand-written, at
    which point an environment problem — a package not installed yet, a Hub
    outage — costs a reviewed recipe and gets an LLM's first draft in its place.
    """
    import hf_tts_solver

    monkeypatch.setattr(hf_tts_solver, "recipe_dir", lambda: tmp_path)
    monkeypatch.setattr(
        hf_tts_solver, "load_recipe_module",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    generated = hf_tts_solver.recipe_path("some/generated-model")
    generated.write_text("PIP_PACKAGES = []\n", encoding="utf-8")
    assert hf_tts_solver.try_load_cached_recipe("some/generated-model") is None
    assert not generated.exists()

    curated = hf_tts_solver.recipe_path("some/curated-model")
    curated.write_text("PIP_PACKAGES = []\n", encoding="utf-8")
    curated.with_suffix(hf_tts_solver.CURATED_MARKER_SUFFIX).write_text("")
    assert hf_tts_solver.try_load_cached_recipe("some/curated-model") is None
    assert curated.exists(), "a curated recipe must survive a load failure"


def test_sync_marks_every_curated_recipe_as_curated(tmp_path):
    """The marker is what buys the protection above, so it has to be written.

    Including for a recipe whose text is already up to date — `sync` skips the
    copy in that case, and skipping the marker with it would leave exactly the
    recipes that have been stable longest unprotected.
    """
    from axory import recipes

    recipes.sync(tmp_path)
    recipes.sync(tmp_path)  # second pass: nothing changes, marker still required
    for stem in recipes.curated_names():
        assert (tmp_path / f"{stem}.curated").is_file(), stem


def test_the_api_digest_reads_a_package_without_importing_it(tmp_path):
    """Importing submodules to introspect them took 3 minutes and timed out.

    Parsing is also the only way to report a module that fails to import, which
    is precisely the module a recipe most needs steering away from.
    """
    import hf_tts_solver

    package = tmp_path / "fakepkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "modeling.py").write_text(
        "import nonexistent_module_that_would_explode\n"
        "class FakeTTSModel:\n    pass\n"
        "class Unrelated:\n    pass\n"
        "def load_audio():\n    pass\n",
        encoding="utf-8",
    )

    digest = hf_tts_solver._package_api_digest(
        ["fakepkg"], python_exe=None, extra_path=str(tmp_path)
    )
    assert "FakeTTSModel" in digest
    assert "load_audio" in digest
    assert "Unrelated" not in digest    # no marker: not part of a load/synthesize


def test_the_digest_skips_packages_nobody_gets_wrong():
    """`transformers` has thousands of symbols and is never the confused import."""
    import hf_tts_solver

    source = "PIP_PACKAGES = ['torch', 'transformers', 'some-tts-pkg', 'numpy']\n"
    assert hf_tts_solver._installed_top_levels(source) == ["some_tts_pkg"]
