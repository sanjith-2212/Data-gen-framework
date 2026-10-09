"""Turn the allocation workbook into an executable, non-overlapping plan.

Two inputs, both in `info/`:

* `axory_data_generation_plan_84models.xlsx` — the authoritative per-model
  target hours, framework, speed factor and language *count*. The operator was
  explicit: "very strictly stick to the number of hours generation stipulated in
  the sheet for each model". Nothing here rounds those up.
* `transcript_manifest.json` — the reference partition the workbook shipped
  with, used as a cross-check.

The workbook's per-model language lists are auto-assigned by rank, and its own
docstring says so: "the auto-assignment is a reasonable default, not a
substitute for checking each model's actual documented languages". So this
module re-derives the partition from the *catalog's* researched language lists
where those exist, and re-runs the same single-cursor-per-pool algorithm. That
keeps the property that makes the whole dataset defensible: no two models ever
draw the same source text, by construction rather than by dedup.

Two adjustments the original partitioner does not make:

* A language a model cannot actually serve (no reference speaker in that
  language, per the operator's rule) is dropped, and its word budget is spread
  over that model's remaining languages — otherwise dropping a language would
  quietly under-deliver against the model's target hours.
* Word budgets are derived from hours at 150 wpm exactly as the sheet does, so
  the totals still reconcile to 3,400.8 hours.

Global variables:
    WORDS_PER_MINUTE: Speaking-rate assumption shared with the workbook.
    REGISTER_MIX: The five text registers and their share of each model's words.
    RANKED_LANGUAGES: Fallback language ranking, verbatim from the workbook.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from axory.config import settings
from axory.logging_setup import get_logger

log = get_logger("axory.plan")

WORDS_PER_MINUTE = 150

REGISTER_MIX: tuple[tuple[str, float], ...] = (
    ("wikipedia", 0.35),
    ("books", 0.25),
    ("conversational", 0.20),
    ("news", 0.12),
    ("instructional", 0.08),
)

RANKED_LANGUAGES: tuple[str, ...] = (
    "en", "zh", "es", "hi", "ar", "fr", "bn", "pt", "ru", "ur",
    "id", "de", "ja", "sw", "mr", "te", "tr", "ta", "vi", "ko",
    "it", "fa", "gu", "pl", "uk", "kn", "ml", "th", "my", "nl",
    "pa", "ro", "el", "cs", "hu", "sv", "he", "fi", "da", "no",
)

_LANG_RANK = {code: i for i, code in enumerate(RANKED_LANGUAGES)}


def register_mix() -> tuple[tuple[str, float], ...]:
    """The register split for the active profile.

    A profile may ship `config_<profile>/registers.json` — a list of
    `[register, fraction]` pairs — to replace the default five registers. The
    Hindi run uses this to draw on spoken-language corpora (conversational
    speech transcripts, radio news, dialect speech) that the default registers
    have no slot for.
    """
    path = settings.config_dir / "registers.json"
    if path.is_file():
        pairs = json.loads(path.read_text(encoding="utf-8"))
        mix = tuple((str(name), float(frac)) for name, frac in pairs)
        total = sum(frac for _, frac in mix)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"{path}: register fractions sum to {total}, not 1")
        return mix
    return REGISTER_MIX


def words_needed(hours: float) -> int:
    """Words of source text required to fill `hours` of speech at 150 wpm."""
    return math.ceil(hours * 60 * WORDS_PER_MINUTE)


def slugify(name: str) -> str:
    """Filesystem- and S3-safe model directory name.

    Matches the reference bucket's style (`MOSS-TTS-Delay`,
    `Fish-OpenAudio-S1-mini`): keep the original casing so the directory is
    recognisable, collapse separators to single hyphens.
    """
    text = unicodedata.normalize("NFKD", name)
    text = text.replace("/", " ").replace("\\", " ")
    text = re.sub(r"[^A-Za-z0-9._+-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-.")
    return text or "model"


@dataclass(frozen=True)
class AllocationRow:
    """One row of the workbook's Allocation sheet, as authored."""

    index: int
    name: str
    n_languages: int
    voice_category: str
    voice_detail: str
    diversity_score: float
    speed: float
    framework: str
    target_hours: float
    gpu_hours: float
    auto_languages: tuple[str, ...]
    notes: str

    @property
    def slug(self) -> str:
        return slugify(self.name)


@dataclass(frozen=True)
class Slice:
    """One model's exclusive claim on a (language, register) text pool."""

    model_slug: str
    language: str
    register: str
    word_start: int
    word_end: int
    word_count: int


@dataclass
class ModelPlan:
    """Everything the runner needs to know before it loads a single weight."""

    row: AllocationRow
    languages: tuple[str, ...]
    slices: list[Slice] = field(default_factory=list)

    @property
    def slug(self) -> str:
        return self.row.slug

    @property
    def name(self) -> str:
        return self.row.name

    @property
    def target_hours(self) -> float:
        return self.row.target_hours

    @property
    def framework(self) -> str:
        return (self.row.framework or "none").strip()

    @property
    def total_words(self) -> int:
        return sum(s.word_count for s in self.slices)

    def hours_per_language(self) -> dict[str, float]:
        """Target hours split evenly across the languages this model will serve."""
        if not self.languages:
            return {}
        share = self.target_hours / len(self.languages)
        return {lang: share for lang in self.languages}


class PoolCursor:
    """One monotonic cursor per (language, register).

    Reproduced from the workbook's partitioner rather than imported, because
    `info/` is an input artefact and should not become a code dependency. The
    guarantee is the same: a cursor only ever advances, so two models cannot be
    handed the same word range in the same pool.
    """

    def __init__(self) -> None:
        self.cursor: dict[tuple[str, str], int] = {}

    def claim(self, language: str, register: str, n_words: int) -> tuple[int, int]:
        key = (language, register)
        start = self.cursor.get(key, 0)
        end = start + n_words
        self.cursor[key] = end
        return start, end


def assign_languages(model_name: str, n_languages: int) -> tuple[str, ...]:
    """Workbook fallback: hash the model name to a rotation of the ranked list."""
    n = max(1, min(int(n_languages), len(RANKED_LANGUAGES)))
    digest = int(hashlib.sha256(model_name.encode("utf-8")).hexdigest(), 16)
    offset = digest % len(RANKED_LANGUAGES)
    rotated = RANKED_LANGUAGES[offset:] + RANKED_LANGUAGES[:offset]
    return rotated[:n]


def choose_languages(
    row: AllocationRow,
    documented: Optional[Sequence[str]],
    unavailable: Iterable[str] = (),
) -> tuple[str, ...]:
    """Resolve the language set a model will actually be asked to speak.

    Preference order:
      1. The model's own documented languages, intersected with the 40 the
         corpus pipeline covers, best-ranked first. This is the operator's
         rule 9 — use what the model really supports, not a rank-order guess.
      2. Pure auto-assignment when nothing is documented.

    A documented list is a ceiling, not a starting point. Topping it up from the
    workbook used to preserve the language *count* the hour budget was sized
    against, and the effect was to hand models languages they cannot speak:
    MeloTTS ships six checkpoints and the sheet asks for ten, so four of its
    languages were English phonemes wearing another language's label. Rule 9 —
    "do a research pass on that", i.e. use what the model really supports —
    outranks the count, and nothing is lost by obeying it: the hour budget is
    split by `hours_per_language`, so a shorter list means more hours each and
    the same total. `target_hours` is what the operator asked us to hit
    strictly, not `n_languages`.

    `unavailable` removes languages we know we cannot serve (no reference
    speaker available, no text pool) before the count is applied.
    """
    blocked = {code.lower() for code in unavailable}
    target_n = max(1, int(row.n_languages))

    chosen: list[str] = []
    if documented:
        supported = {code.lower() for code in documented}
        for code in RANKED_LANGUAGES:
            if code in supported and code not in blocked:
                chosen.append(code)
            if len(chosen) >= target_n:
                break

    if not documented and len(chosen) < target_n:
        for code in row.auto_languages or assign_languages(row.name, target_n):
            if code not in chosen and code not in blocked:
                chosen.append(code)
            if len(chosen) >= target_n:
                break

    if not chosen:
        chosen = [code for code in RANKED_LANGUAGES if code not in blocked][:1]

    chosen.sort(key=lambda code: _LANG_RANK.get(code, 999))
    return tuple(chosen[:target_n])


def _load_allocation_json(path: Path) -> list[AllocationRow]:
    """A profile's allocation as JSON: a list of objects, one per model.

    Same fields as the workbook's columns. `index` defaults to list position
    (1-based) and is what a frozen plan refers back to, so append new models at
    the end rather than inserting them.
    """
    rows: list[AllocationRow] = []
    for position, item in enumerate(json.loads(path.read_text(encoding="utf-8")), 1):
        languages = tuple(item.get("languages") or ())
        rows.append(AllocationRow(
            index=int(item.get("index", position)),
            name=str(item["name"]).strip(),
            n_languages=int(item.get("n_languages") or len(languages) or 1),
            voice_category=str(item.get("voice_category", "")).strip(),
            voice_detail=str(item.get("voice_detail", "")).strip(),
            diversity_score=float(item.get("diversity_score", 0) or 0),
            speed=float(item.get("speed", 1) or 1),
            framework=str(item.get("framework", "none") or "none").strip(),
            target_hours=float(item.get("target_hours", 0) or 0),
            gpu_hours=float(item.get("gpu_hours", 0) or 0),
            auto_languages=languages,
            notes=str(item.get("notes", "")).strip(),
        ))
    log.info("loaded %d allocation rows from %s", len(rows), path)
    return rows


def load_allocation(xlsx_path: Optional[Path] = None) -> list[AllocationRow]:
    """Parse the Allocation sheet into typed rows, in workbook order.

    Workbook order is load-bearing: the pool cursors hand out slices in this
    order, so changing it would change every model's text. A `.json` path is
    read as a profile allocation instead (see `_load_allocation_json`).
    """
    path = Path(xlsx_path or settings.allocation_xlsx)
    if path.suffix.lower() == ".json":
        return _load_allocation_json(path)

    import openpyxl  # imported lazily; only planning needs it

    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    sheet = workbook["Allocation"]
    rows: list[AllocationRow] = []
    for values in sheet.iter_rows(values_only=True):
        if not values or not isinstance(values[0], int):
            continue
        langs = tuple(
            code.strip() for code in str(values[11] or "").split(",") if code.strip()
        )
        rows.append(
            AllocationRow(
                index=int(values[0]),
                name=str(values[1]).strip(),
                n_languages=int(values[2] or 1),
                voice_category=str(values[3] or "").strip(),
                voice_detail=str(values[4] or "").strip(),
                diversity_score=float(values[5] or 0),
                speed=float(values[6] or 1),
                framework=str(values[7] or "none").strip(),
                target_hours=float(values[8] or 0),
                gpu_hours=float(values[9] or 0),
                auto_languages=langs,
                notes=str(values[12] or "").strip(),
            )
        )
    workbook.close()
    log.info("loaded %d allocation rows from %s", len(rows), path)
    return rows


def build_plans(
    rows: Sequence[AllocationRow],
    documented_languages: Optional[dict[str, Sequence[str]]] = None,
    unavailable: Optional[dict[str, Sequence[str]]] = None,
) -> list[ModelPlan]:
    """Produce the full non-overlapping partition across all models.

    `documented_languages` and `unavailable` are keyed by model slug. Both are
    optional: with neither, this reproduces the workbook's own manifest exactly.
    """
    documented_languages = documented_languages or {}
    unavailable = unavailable or {}
    pools = PoolCursor()
    plans: list[ModelPlan] = []

    for row in rows:
        languages = choose_languages(
            row,
            documented_languages.get(row.slug) or documented_languages.get(row.name),
            unavailable.get(row.slug) or unavailable.get(row.name) or (),
        )
        total_words = words_needed(row.target_hours)
        words_per_lang = math.ceil(total_words / len(languages))
        plan = ModelPlan(row=row, languages=languages)
        for language in languages:
            for register, fraction in register_mix():
                n_words = max(1, round(words_per_lang * fraction))
                start, end = pools.claim(language, register, n_words)
                plan.slices.append(
                    Slice(row.slug, language, register, start, end, n_words)
                )
        plans.append(plan)

    log.info(
        "built %d model plans, %d slices, %d words total",
        len(plans),
        sum(len(p.slices) for p in plans),
        sum(p.total_words for p in plans),
    )
    return plans


def verify_no_overlap(plans: Sequence[ModelPlan]) -> list[tuple]:
    """Structural check: no two slices in a pool may share a word index."""
    by_pool: dict[tuple[str, str], list[tuple[int, int, str]]] = {}
    for plan in plans:
        for s in plan.slices:
            by_pool.setdefault((s.language, s.register), []).append(
                (s.word_start, s.word_end, s.model_slug)
            )
    violations = []
    for key, ranges in by_pool.items():
        ranges.sort()
        for i in range(1, len(ranges)):
            if ranges[i][0] < ranges[i - 1][1]:
                violations.append((key, ranges[i - 1], ranges[i]))
    return violations


def pool_requirements(plans: Sequence[ModelPlan]) -> dict[tuple[str, str], int]:
    """Total words each (language, register) pool must contain to satisfy the plan."""
    needed: dict[tuple[str, str], int] = {}
    for plan in plans:
        for s in plan.slices:
            key = (s.language, s.register)
            needed[key] = max(needed.get(key, 0), s.word_end)
    return needed


def save_plan(plans: Sequence[ModelPlan], path: Optional[Path] = None) -> Path:
    """Freeze the plan to JSON so a resumed run reuses the identical partition.

    Re-deriving the plan on every start would be fine only as long as the
    catalog never changes; the moment a language is added or a model skipped,
    the cursors shift and a resumed run would draw different text than the one
    it is resuming. Freezing removes that class of bug entirely.
    """
    out = Path(path or (settings.work_dir / "plan_v1.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "index": p.row.index,
            "name": p.name,
            "slug": p.slug,
            "framework": p.framework,
            "speed": p.row.speed,
            "voice_category": p.row.voice_category,
            "target_hours": p.target_hours,
            "languages": list(p.languages),
            "slices": [
                {
                    "language": s.language,
                    "register": s.register,
                    "word_start": s.word_start,
                    "word_end": s.word_end,
                    "word_count": s.word_count,
                }
                for s in p.slices
            ],
        }
        for p in plans
    ]
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    log.info("plan frozen to %s", out)
    return out


def load_plan(path: Optional[Path] = None) -> Optional[list[ModelPlan]]:
    """Read back a frozen plan, or None if there isn't one yet."""
    src = Path(path or (settings.work_dir / "plan_v1.json"))
    if not src.is_file():
        return None
    payload = json.loads(src.read_text(encoding="utf-8"))
    by_index = {row.index: row for row in load_allocation()}
    plans: list[ModelPlan] = []
    for item in payload:
        row = by_index.get(item["index"])
        if row is None:
            log.warning("frozen plan references unknown model index %s", item.get("index"))
            continue
        plan = ModelPlan(row=row, languages=tuple(item["languages"]))
        plan.slices = [
            Slice(item["slug"], s["language"], s["register"], s["word_start"],
                  s["word_end"], s["word_count"])
            for s in item["slices"]
        ]
        plans.append(plan)
    log.info("loaded frozen plan with %d models from %s", len(plans), src)
    return plans
