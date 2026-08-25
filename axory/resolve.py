"""Work out how to load every model, once, and cache the answer.

Resolution and generation are different problems and this splits them apart.

Resolution is a one-off research task: given a Hub id, find *some* way to get a
WAV out of it. `hf_tts_solver` does this in tiers — a cached recipe, then
`transformers.pipeline`, then the generic `Auto*` classes, then a pip-hint
install, then an LLM that reads the README and writes a recipe, then the same in
an isolated virtualenv. The expensive tiers involve downloading a repo, pip
installing an upstream project, and calling out to a language model. None of
that should happen while 16 GPU workers are meant to be producing audio.

Generation is a throughput task, and by then the answer must already be known.
The recipe cache under `.cache/tts_recipes/` is what carries the answer across:
once a model resolves, every later worker loads it in seconds from the cached
recipe with no network and no LLM.

So `axory resolve` runs first, alone, and does the slow work: it brings up a
local coder LLM on one GPU (there is no reachable hosted one — see
`axory.solver_llm`), then walks the catalog one model at a time on the other
GPU, loading each and synthesising a probe clip. What resolves gets a cached
recipe; what does not gets a recorded reason. Then the LLM is shut down and its
weights evicted, so generation starts with both GPUs and the full disk.

It is resumable by construction: a model that already resolved is skipped on the
next invocation, because the report says so and the recipe is on disk.

Global variables:
    REPORT_PATH: where the per-model outcome is written after every model.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from axory import diskguard, recipes
from axory.config import settings
from axory.logging_setup import event, get_logger
from axory.runners.registry import make_spec
from axory.smoke import measure

log = get_logger("axory.resolve")

REPORT_PATH = settings.config_dir / "resolve_report.json"

# Outcomes that a later invocation should not retry.
_TERMINAL = ("resolved", "gated")

# Per-model ceiling. The solver's slowest path clones a repo, builds a venv,
# and downloads weights, which legitimately takes minutes; past half an hour
# it is stuck, and there are 83 other models waiting for the GPU.
LOAD_TIMEOUT_SEC = 1800.0


@dataclass
class Resolution:
    """What happened when we tried to make one model produce audio."""

    slug: str
    name: str
    repo_id: str
    status: str = "pending"        # resolved | failed | gated | skipped
    kind: str = ""                 # which solver tier won
    recipe: str = ""               # cached recipe file, if one was written
    curated: bool = False          # recipe is hand-written and in the repo
    load_seconds: float = 0.0
    reason: str = ""
    attempts: int = 0
    resolved_at: float = 0.0

    def line(self) -> str:
        head = f"{self.slug:<32} {self.status:<9} {self.kind or '-':<18}"
        if self.reason:
            head += f" {self.reason[:60]}"
        return head


def _load_report(path: Path) -> dict[str, Resolution]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("ignoring unreadable resolve report %s: %s", path, exc)
        return {}
    out: dict[str, Resolution] = {}
    for row in payload.get("models", []):
        known = {f for f in Resolution.__dataclass_fields__}
        out[row["slug"]] = Resolution(**{k: v for k, v in row.items() if k in known})
    return out


def save_report(
    results: dict[str, Resolution], path: Optional[Path] = None
) -> Path:
    """Persist after every model — a killed run must not lose its progress."""
    target = path or REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.time(),
        "models": [asdict(r) for r in results.values()],
    }
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def _recipe_state(repo_id: str) -> tuple[str, bool]:
    """(cached recipe path or '', whether it is the curated one)."""
    from hf_tts_solver import recipe_path  # noqa: PLC0415  (heavy import)

    path = recipe_path(repo_id)
    if not path.is_file():
        return "", False
    curated = recipes.recipe_for(repo_id)
    same = bool(
        curated
        and curated.read_text(encoding="utf-8") == path.read_text(encoding="utf-8")
    )
    return str(path), same


def resolve_one(
    entry: dict, *, framework: str, language: str = "en", gpus: Sequence[int] = (),
    load_timeout: float = LOAD_TIMEOUT_SEC,
) -> Resolution:
    """Load one model in a child process and make it synthesise once.

    Deliberately reuses `smoke.measure` rather than a private loading path: if
    resolution used different code from the smoke test, a model could resolve
    here and still fail there, which is the one thing this pass exists to
    prevent. `language` is part of that: `smoke.probe_model` probes with
    `plan.languages[0]`, so this pass has to as well. It used to default to
    English for everything, and Irodori-TTS — a Japanese-only model whose recipe
    correctly refuses any other language — was recorded as `failed` on a request
    it was never going to be asked for during generation.
    """
    result = Resolution(
        slug=str(entry.get("slug") or entry.get("name", "")),
        name=str(entry.get("name", "")),
        repo_id=str(entry.get("repo_id", "")),
        attempts=1,
    )
    accel = entry.get("accel")
    spec = make_spec(
        name=result.name, repo_id=result.repo_id, framework=framework,
        staging_dir=str(settings.staging_dir),
        supports_cloning=str(entry.get("voice", "")).lower() == "clone",
        needs_ref_text=bool(entry.get("needs_ref_text", False)),
        language_hint="per-request",
        # Resolve through the backend the model will generate with, so an
        # accelerated model that only works on the generic path is discovered
        # here rather than on the first hour of the real run.
        extra={"accel": accel} if accel else None,
    )

    measurement = measure(spec, 1, 1, language=language, clips=1, gpus=gpus,
                          load_timeout=load_timeout)
    result.load_seconds = measurement.load_seconds
    result.kind = measurement.kind

    if measurement.error:
        lowered = measurement.error.lower()
        result.status = "gated" if "gated" in lowered else "failed"
        result.reason = measurement.error
    elif measurement.clips_ok == 0:
        result.status = "failed"
        result.reason = "loaded but produced no usable audio"
    else:
        result.status = "resolved"
        result.resolved_at = time.time()

    result.recipe, result.curated = _recipe_state(result.repo_id)
    return result


def run(
    entries: Sequence[dict],
    *,
    frameworks: dict[str, str],
    languages: Optional[dict[str, str]] = None,
    excluded: Optional[dict[str, str]] = None,
    use_llm: bool = True,
    force: bool = False,
    report_path: Optional[Path] = None,
    llm_gpu: int = 1,
    worker_gpu: int = 0,
    evict_llm: bool = False,
) -> dict[str, Resolution]:
    """Resolve every entry, with a local LLM up for the duration.

    `frameworks` maps slug -> the sheet's framework column, so an accelerated
    model is resolved through the same backend it will generate with, and
    `languages` maps slug -> the language the smoke test will probe it in, so a
    model that does not speak English is not failed for not speaking English.
    `excluded` maps slug -> why the catalog will not offer it at all, and exists
    only so those rows carry that reason in the report instead of a stale one.

    `evict_llm` deletes the coder checkpoint afterwards. Off by default because
    resolution is iterative — a failed model gets another attempt once its
    recipe is fixed — and re-downloading 31 GB between attempts costs more than
    the disk it frees. Turn it on for the last pass before generation starts.
    """
    path = report_path or REPORT_PATH
    results = _load_report(path)

    # A row the catalog calls unsupported is never handed to this pass, so
    # without this it keeps whatever verdict it had the last time it *was*
    # attempted — which for all four of them is a stale `failed` from before
    # anyone worked out that they are not text-to-speech models. Reading the
    # report should not require knowing that.
    for slug, reason in (excluded or {}).items():
        row = results.get(slug)
        if row is None:
            continue
        if row.status != "unsupported":
            row.status = "unsupported"
            row.reason = reason
            row.kind = ""

    # Sync before deciding what to skip: a curated recipe that has changed since
    # the last pass makes a previous "failed" verdict stale, and re-running it
    # is the whole point of having written the recipe.
    for name in recipes.sync_once():
        for resolution in results.values():
            if resolution.status != "resolved" and Path(resolution.recipe).stem == name:
                resolution.status = "pending"
                resolution.reason = "curated recipe changed; retrying"

    todo = [
        entry for entry in entries
        if force
        or results.get(str(entry.get("slug"))) is None
        or results[str(entry["slug"])].status not in _TERMINAL
    ]
    already = len(entries) - len(todo)
    if already:
        log.info("%d model(s) already resolved in %s; %d to go",
                 already, path.name, len(todo))
    if not todo:
        # Still save: `excluded` may have rewritten a row above, and a pass with
        # nothing left to attempt is exactly when that rewrite matters.
        save_report(results, path)
        return results

    server = None
    try:
        if use_llm:
            from axory.solver_llm import SERVED_NAME, LocalLLMServer  # noqa: PLC0415

            server = LocalLLMServer(gpu=llm_gpu).__enter__()
            # `pool._apply_solver_llm_env` re-reads these per spawn, which is
            # how a port chosen at runtime reaches every worker.
            os.environ["AXORY_SOLVER_LLM"] = "1"
            os.environ["AXORY_SOLVER_LLM_BACKEND"] = "openai_compat"
            os.environ["AXORY_SOLVER_LLM_BASE_URL"] = server.base_url
            os.environ["AXORY_SOLVER_LLM_MODEL"] = SERVED_NAME
            os.environ["AXORY_SOLVER_LLM_API_KEY"] = "local"
        else:
            os.environ["AXORY_SOLVER_LLM"] = "0"

        # Workers get the GPU the LLM is not on. Sharing would work — there is
        # 96 GB a side — but a 15 GB codec model landing next to a 60 GB server
        # is exactly the allocation failure that is hardest to read in a log.
        worker_gpus = (worker_gpu,) if server is not None else ()

        for index, entry in enumerate(todo, start=1):
            slug = str(entry.get("slug") or entry.get("name", ""))
            log.info("=== resolve [%d/%d] %s (%s) ===",
                     index, len(todo), slug, entry.get("repo_id"))
            previous = results.get(slug)
            try:
                result = resolve_one(
                    entry, framework=frameworks.get(slug, "none"),
                    language=(languages or {}).get(slug) or "en",
                    gpus=worker_gpus,
                )
            except Exception as exc:
                log.exception("resolving %s crashed", slug)
                result = Resolution(
                    slug=slug, name=str(entry.get("name", "")),
                    repo_id=str(entry.get("repo_id", "")),
                    status="failed", reason=f"{type(exc).__name__}: {exc}"[:300],
                )
            if previous is not None:
                result.attempts = previous.attempts + 1
            results[slug] = result

            log.info("%s -> %s%s", slug, result.status,
                     f" via {result.kind}" if result.kind else "")
            event("resolve.model", slug=slug, status=result.status,
                  curated=result.curated, load_sec=round(result.load_seconds, 1))
            save_report(results, path)
            diskguard.evict_model_weights(slug, [str(entry.get("repo_id", ""))])
    finally:
        if server is not None:
            server.__exit__(None, None, None)
            if evict_llm:
                server.evict_weights()

    save_report(results, path)
    return results


def report(results: Iterable[Resolution]) -> str:
    rows = list(results)
    lines = [f"{'model':<32} {'status':<9} {'tier':<18} reason", "-" * 100]
    lines += [row.line() for row in rows]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    lines += [
        "-" * 100,
        f"{len(rows)} models: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())),
        f"{sum(1 for r in rows if r.curated)} using a curated (hand-written) recipe",
    ]
    return "\n".join(lines)
