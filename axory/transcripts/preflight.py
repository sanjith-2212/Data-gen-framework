"""Prove every corpus source is really loadable before generation starts.

The operator's instruction was explicit: "check source etc before starting
generation". A source that 404s is cheap to discover now and expensive to
discover eight hours into a run, when a worker blocks on a dataset that no
longer exists and the GPUs idle.

This probes each distinct (dataset, config) exactly once — the same FineWeb-2
config backs the fallback for four registers, and re-checking it four times per
language would mean 800 network round-trips instead of a couple of hundred. A
probe pulls one real row and one real utterance through the segmenter, so it
verifies three things at once: the dataset resolves, the expected text column
exists, and the text survives the language/script filter.

Results land in `config_v1/source_preflight.json` and in the ledger, so the
planner can see which pools will need a fallback before a single GPU is warmed.

Global variables:
    PROBE_TIMEOUT_SEC: wall-clock budget for one source probe.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from axory.config import settings
from axory.ledger import Ledger
from axory.logging_setup import event, get_logger
from axory.transcripts import sources as src
from axory.transcripts.segment import segment

log = get_logger("axory.transcripts.preflight")

OUTPUT_PATH = settings.config_dir / "source_preflight.json"
PROBE_TIMEOUT_SEC = 240.0
_PROBE_WORKERS = 8

# Documents to pull before giving up on finding one usable utterance. Some
# corpora open with boilerplate or stub articles that the script filter drops.
_MAX_DOCUMENTS = 40

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_ERROR = "error"


@dataclass
class ProbeResult:
    """Outcome of one (dataset, config) probe."""

    key: str
    dataset: str
    config: str
    label: str
    status: str
    detail: str = ""
    sample: str = ""
    elapsed_sec: float = 0.0

    @property
    def usable(self) -> bool:
        return self.status == STATUS_OK


def probe_source(source: src.CorpusSource, language: str, token: str = "") -> ProbeResult:
    """Pull one usable utterance out of a source, or report why we could not."""
    started = time.time()
    key = source.describe()
    per_second = settings.words_per_minute / 60.0
    target = settings.target_clip_sec * per_second
    ceiling = settings.max_clip_sec * per_second

    try:
        stream = src.iter_texts(source, token=token)
        for seen, document in enumerate(stream, start=1):
            for utterance in segment(
                document, language, target_words=target, max_words=ceiling
            ):
                return ProbeResult(
                    key=key, dataset=source.dataset, config=source.config or "",
                    label=source.label, status=STATUS_OK,
                    sample=utterance.text[:160],
                    elapsed_sec=round(time.time() - started, 2),
                )
            if seen >= _MAX_DOCUMENTS:
                return ProbeResult(
                    key=key, dataset=source.dataset, config=source.config or "",
                    label=source.label, status=STATUS_EMPTY,
                    detail=f"{seen} documents yielded no {language} utterance "
                           "(wrong language or unusable text)",
                    elapsed_sec=round(time.time() - started, 2),
                )
            if time.time() - started > PROBE_TIMEOUT_SEC:
                return ProbeResult(
                    key=key, dataset=source.dataset, config=source.config or "",
                    label=source.label, status=STATUS_ERROR,
                    detail=f"timed out after {PROBE_TIMEOUT_SEC:.0f}s",
                    elapsed_sec=round(time.time() - started, 2),
                )
    except Exception as exc:
        return ProbeResult(
            key=key, dataset=source.dataset, config=source.config or "",
            label=source.label, status=STATUS_ERROR,
            detail=f"{type(exc).__name__}: {exc}"[:300],
            elapsed_sec=round(time.time() - started, 2),
        )

    return ProbeResult(
        key=key, dataset=source.dataset, config=source.config or "",
        label=source.label, status=STATUS_EMPTY, detail="stream ended with no rows",
        elapsed_sec=round(time.time() - started, 2),
    )


def run(
    pairs: list[tuple[str, str]],
    *,
    ledger: Optional[Ledger] = None,
    token: str = "",
    output: Optional[Path] = None,
    workers: int = _PROBE_WORKERS,
) -> dict:
    """Probe every source backing `pairs` and write the report.

    Returns a dict with per-pool viability: which source will actually serve
    each (language, register), and which pools have no working source at all.
    """
    token = token or settings.hf_token

    # One probe per distinct (dataset, config, language) — the language matters
    # because the script filter is language-specific even when the config is not.
    probes: dict[tuple[str, str], src.CorpusSource] = {}
    chains: dict[tuple[str, str], list[src.CorpusSource]] = {}
    for language, register in pairs:
        chain = src.chain_for(language, register)
        chains[(language, register)] = chain
        for source in chain:
            probes.setdefault((source.describe(), language), source)

    log.info(
        "pre-flight: %d pools, %d distinct source probes, %d workers",
        len(pairs), len(probes), workers,
    )
    results: dict[tuple[str, str], ProbeResult] = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(probe_source, source, language, token): (key, language)
            for (key, language), source in probes.items()
        }
        for future in as_completed(futures):
            key, language = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                source = probes[(key, language)]
                result = ProbeResult(
                    key=key, dataset=source.dataset, config=source.config or "",
                    label=source.label, status=STATUS_ERROR,
                    detail=f"probe crashed: {type(exc).__name__}: {exc}"[:300],
                )
            results[(key, language)] = result
            completed += 1
            level = log.info if result.usable else log.warning
            level(
                "[%d/%d] %-6s %-8s %s %s",
                completed, len(probes), language, result.status, key,
                result.detail or result.sample[:60],
            )

    report = _summarise(pairs, chains, results, ledger)
    destination = output or OUTPUT_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(destination)
    log.info("pre-flight report written to %s", destination)
    return report


def _summarise(
    pairs: list[tuple[str, str]],
    chains: dict[tuple[str, str], list[src.CorpusSource]],
    results: dict[tuple[str, str], ProbeResult],
    ledger: Optional[Ledger],
) -> dict:
    pools: dict[str, dict] = {}
    dead: list[str] = []
    fallback_only: list[str] = []

    for language, register in pairs:
        chain = chains[(language, register)]
        usable = []
        for source in chain:
            result = results.get((source.describe(), language))
            if result and result.usable:
                usable.append({
                    "label": source.label,
                    "key": source.describe(),
                    "is_fallback": source.is_fallback,
                })
        name = f"{language}/{register}"
        primary = usable[0] if usable else None
        pools[name] = {
            "language": language,
            "register": register,
            "usable_sources": usable,
            "primary": primary["label"] if primary else None,
            "register_faithful": bool(primary and not primary["is_fallback"]),
            "chain": [s.describe() for s in chain],
        }
        if not usable:
            dead.append(name)
            if ledger is not None:
                ledger.record_skip("pool", name, "no working source in chain")
        elif primary and primary["is_fallback"]:
            fallback_only.append(name)

    probe_rows = {
        f"{language}|{key}": asdict(result)
        for (key, language), result in sorted(results.items())
    }
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pool_count": len(pairs),
        "dead_pools": dead,
        "fallback_only_pools": fallback_only,
        "probe_count": len(results),
        "probes_ok": sum(1 for r in results.values() if r.usable),
        "pools": pools,
        "probes": probe_rows,
    }
    event(
        "preflight.done", pools=len(pairs), dead=len(dead),
        fallback_only=len(fallback_only),
        probes_ok=summary["probes_ok"], probes=len(results),
    )
    log.info(
        "pre-flight: %d/%d probes usable; %d pools dead; %d pools fallback-only",
        summary["probes_ok"], len(results), len(dead), len(fallback_only),
    )
    if dead:
        log.error("pools with NO working source: %s", ", ".join(dead))
    return summary


def load_report(path: Optional[Path] = None) -> dict:
    target = path or OUTPUT_PATH
    if not target.is_file():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))
