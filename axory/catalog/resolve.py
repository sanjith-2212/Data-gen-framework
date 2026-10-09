"""Research pass: verify every model's real source and real languages.

The operator asked for two things this module implements literally:

* rule 8 — "if you can't find model source (getting weights and loading it)
  skip and report";
* rule 9 — "do a research pass" on each model's actual documented languages,
  rather than trusting the workbook's rank-order auto-assignment.

The pass is done against the Hugging Face Hub API rather than by recall, because
recall is exactly the thing that produces a plausible repo ID that 404s three
days into a run. For each workbook row:

  1. probe each candidate repo in order;
  2. if none resolve, search the Hub for the row's search terms, restricted to
     text-to-speech / text-to-audio pipelines, and take the most-downloaded
     plausible hit;
  3. read the resolved card's `language` metadata and tags, intersect with the
     40 languages the corpus pipeline covers, and prefer that over the hand
     entered list only when the card is actually informative;
  4. classify the outcome: ok / gated / not_found / unsupported.

`gated` is deliberately *not* the same as `not_found`. The operator's rule 14:
warn, skip to a model that does have access, and let a later run pick it up once
the licence is accepted. So gated rows stay in the catalog with a flag instead of
being deleted, and `axory catalog --recheck` can flip them without a re-plan.

`unsupported` is the third kind of no. The repo is public and the weights
download, but the model cannot be driven from what this pipeline has — a scraped
prose transcript and a speech reference clip. SoulX-Singer wants a musical score.
No amount of retrying or licence-accepting changes that, so the row is decided in
this module from `ModelSource.unsupported` without a Hub round-trip, and the
reason travels into the catalog for the operator's report.

Global variables:
    OUTPUT_PATH: Where the verified catalog is written.
    SUPPORTED_LANGUAGES: The 40 codes the corpus pipeline can serve.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from axory.catalog.models import MODELS, ModelSource, match_names, source_for
from axory.config import settings
from axory.logging_setup import event, get_logger
from axory.plan import RANKED_LANGUAGES, slugify

log = get_logger("axory.catalog.resolve")

OUTPUT_PATH = settings.config_dir / "catalog_resolved.json"
SUPPORTED_LANGUAGES = set(RANKED_LANGUAGES)

STATUS_OK = "ok"
STATUS_GATED = "gated"
STATUS_NOT_FOUND = "not_found"
# The weights are right there and download fine, but the model cannot be driven
# from a prose transcript and a speech reference — see `ModelSource.unsupported`.
# Kept distinct from `not_found` so the report says why, and so a recheck does
# not spend a Hub round-trip rediscovering that the repo exists.
STATUS_UNSUPPORTED = "unsupported"

# Hub metadata sometimes uses three-letter or locale-tagged codes; normalise the
# ones that actually occur in TTS model cards to our two-letter set.
_LANG_ALIASES = {
    "eng": "en", "zho": "zh", "cmn": "zh", "chi": "zh", "spa": "es", "hin": "hi",
    "ara": "ar", "fra": "fr", "fre": "fr", "ben": "bn", "por": "pt", "rus": "ru",
    "urd": "ur", "ind": "id", "deu": "de", "ger": "de", "jpn": "ja", "swa": "sw",
    "mar": "mr", "tel": "te", "tur": "tr", "tam": "ta", "vie": "vi", "kor": "ko",
    "ita": "it", "fas": "fa", "per": "fa", "guj": "gu", "pol": "pl", "ukr": "uk",
    "kan": "kn", "mal": "ml", "tha": "th", "mya": "my", "bur": "my", "nld": "nl",
    "dut": "nl", "pan": "pa", "ron": "ro", "rum": "ro", "ell": "el", "gre": "el",
    "ces": "cs", "cze": "cs", "hun": "hu", "swe": "sv", "heb": "he", "fin": "fi",
    "dan": "da", "nor": "no", "nob": "no", "nno": "no",
}


def normalise_language(code: str) -> str:
    """Reduce a Hub language tag to a bare two-letter code we can act on."""
    text = str(code or "").strip().lower().replace("_", "-")
    if not text:
        return ""
    base = text.split("-")[0]
    base = _LANG_ALIASES.get(base, base)
    return base if len(base) == 2 else ""


@dataclass
class ResolvedModel:
    """The verified truth about one workbook row."""

    name: str
    slug: str
    status: str
    repo_id: str = ""
    engine: str = "unknown"
    voice: str = "clone"
    # Carried through from `ModelSource`; see the note on the field there.
    needs_ref_text: bool = False
    languages: list[str] = field(default_factory=list)
    language_source: str = "curated"   # card | curated | workbook
    downloads: int = 0
    gated: str = ""
    has_weights: bool = False
    library: str = ""
    pipeline_tag: str = ""
    shares_weights_with: Optional[str] = None
    note: str = ""
    reason: str = ""
    checked_at: float = 0.0
    # Preset voices to rotate through, {language: [names]} (see generate.py).
    voices: dict = field(default_factory=dict)
    license: str = ""


def _weight_files(siblings: Iterable[Any]) -> list[str]:
    names = []
    for sib in siblings or ():
        name = getattr(sib, "rfilename", "") or ""
        if name.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf")):
            names.append(name)
    return names


def _card_languages(info: Any) -> list[str]:
    """Pull language codes out of card metadata and tags, normalised and deduped."""
    found: list[str] = []
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    raw: list[str] = []
    if card is not None:
        value = card.get("language") if hasattr(card, "get") else getattr(card, "language", None)
        if isinstance(value, str):
            raw = [value]
        elif isinstance(value, (list, tuple)):
            raw = [str(v) for v in value]
    for tag in getattr(info, "tags", None) or ():
        text = str(tag)
        if text.startswith("language:"):
            raw.append(text.split(":", 1)[1])
    for item in raw:
        code = normalise_language(item)
        if code and code in SUPPORTED_LANGUAGES and code not in found:
            found.append(code)
    return found


def _probe(api: Any, repo_id: str, token: str) -> tuple[str, Optional[Any], str]:
    """Return (status, info, reason) for one candidate repo."""
    from huggingface_hub.utils import (
        EntryNotFoundError, GatedRepoError, HfHubHTTPError,
        RepositoryNotFoundError,
    )

    try:
        info = api.model_info(repo_id, token=token or None, files_metadata=False)
        return STATUS_OK, info, ""
    except GatedRepoError as exc:
        return STATUS_GATED, None, f"gated: {exc}"[:300]
    except (RepositoryNotFoundError, EntryNotFoundError) as exc:
        return STATUS_NOT_FOUND, None, f"not found: {type(exc).__name__}"
    except HfHubHTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", 0)
        if status_code in (401, 403):
            return STATUS_GATED, None, f"http {status_code}: access not granted"
        return STATUS_NOT_FOUND, None, f"http {status_code}: {exc}"[:300]
    except Exception as exc:  # network flake, DNS, proxy — treat as unresolved
        return STATUS_NOT_FOUND, None, f"{type(exc).__name__}: {exc}"[:300]


def _search(api: Any, terms: Iterable[str], token: str) -> list[Any]:
    """Hub search over the row's terms, TTS pipelines first, then unfiltered."""
    hits: list[Any] = []
    seen: set[str] = set()
    for term in terms:
        for pipeline in ("text-to-speech", "text-to-audio", None):
            try:
                results = api.list_models(
                    search=term,
                    pipeline_tag=pipeline,
                    sort="downloads",
                    limit=10,
                    token=token or None,
                )
            except TypeError as exc:
                # A signature change in huggingface_hub must be loud, not
                # silently swallowed into "model not found" — that turns a
                # library upgrade into 21 phantom missing models.
                log.error("hub search API mismatch (upgrade broke the call): %s", exc)
                raise
            except Exception as exc:
                log.debug("hub search failed term=%r pipeline=%s: %s", term, pipeline, exc)
                continue
            for item in results:
                rid = getattr(item, "id", "")
                if rid and rid not in seen:
                    seen.add(rid)
                    hits.append(item)
            if hits:
                break
        if hits:
            break
    return hits


def resolve_one(api: Any, source: ModelSource, token: str) -> ResolvedModel:
    """Verify a single row against the Hub."""
    result = ResolvedModel(
        name=source.name,
        slug=slugify(source.name),
        status=STATUS_NOT_FOUND,
        engine=source.engine,
        voice=source.voice,
        needs_ref_text=source.needs_ref_text,
        languages=list(source.languages),
        shares_weights_with=source.shares_weights_with,
        note=source.note,
        checked_at=time.time(),
    )

    if source.unsupported:
        # Rule 8, "skip and report", for the case where finding the weights was
        # never the problem. No probe: the answer does not depend on the Hub.
        result.status = STATUS_UNSUPPORTED
        result.repo_id = source.candidates[0] if source.candidates else ""
        result.reason = source.unsupported
        return result

    reasons: list[str] = []
    for repo_id in source.candidates:
        status, info, reason = _probe(api, repo_id, token)
        if status == STATUS_OK and info is not None:
            result.status = STATUS_OK
            result.repo_id = repo_id
            break
        if status == STATUS_GATED:
            # Remember it, but keep probing: an ungated alternative is better
            # than making the operator accept a licence to proceed.
            result.status = STATUS_GATED
            result.repo_id = result.repo_id or repo_id
            result.gated = repo_id
        reasons.append(f"{repo_id} -> {reason}")

    info: Optional[Any] = None
    if result.status == STATUS_OK:
        _, info, _ = _probe(api, result.repo_id, token)

    if result.status != STATUS_OK and source.search_terms:
        for item in _search(api, source.search_terms, token):
            repo_id = getattr(item, "id", "")
            status, probed, reason = _probe(api, repo_id, token)
            if status == STATUS_OK and probed is not None and _weight_files(
                getattr(probed, "siblings", None)
            ):
                result.status = STATUS_OK
                result.repo_id = repo_id
                result.reason = f"resolved by hub search on {source.search_terms[0]!r}"
                info = probed
                break
            reasons.append(f"search:{repo_id} -> {reason}")

    if info is not None:
        weights = _weight_files(getattr(info, "siblings", None))
        result.has_weights = bool(weights)
        result.downloads = int(getattr(info, "downloads", 0) or 0)
        result.library = str(getattr(info, "library_name", "") or "")
        result.pipeline_tag = str(getattr(info, "pipeline_tag", "") or "")
        gated_flag = getattr(info, "gated", False)
        if gated_flag:
            result.gated = str(gated_flag)
        card_languages = _card_languages(info)
        if len(card_languages) >= len(result.languages) and card_languages:
            # The card wins when it is at least as informative as our curated
            # list; a card listing two languages does not override a curated
            # list of thirteen, because multilingual cards are often under-tagged.
            result.languages = card_languages
            result.language_source = "card"
        if not result.has_weights:
            result.status = STATUS_NOT_FOUND
            reasons.append(f"{result.repo_id} -> no weight files in repo")

    if result.status == STATUS_NOT_FOUND and not result.reason:
        result.reason = "; ".join(reasons[:6])[:900] or "no candidates and no search hits"
    if result.status == STATUS_GATED and not result.reason:
        result.reason = "; ".join(reasons[:6])[:900]

    return result


def resolve_all(
    names: Optional[Iterable[str]] = None,
    output: Optional[Path] = None,
    token: str = "",
) -> dict[str, ResolvedModel]:
    """Run the research pass over the catalog and persist the result."""
    from huggingface_hub import HfApi

    api = HfApi()
    hf_token = token or settings.hf_token
    # `match_names` and not the raw strings: callers pass slugs, `MODELS` is
    # keyed by name, and resolving the difference by falling through to a stub
    # invents rows. See `axory.catalog.models.match_names`.
    wanted = match_names(names) if names else list(MODELS.keys())

    out_path = Path(output or OUTPUT_PATH)
    existing: dict[str, dict] = {}
    if out_path.is_file():
        try:
            existing = {
                item["name"]: item for item in json.loads(out_path.read_text(encoding="utf-8"))
            }
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            log.warning("existing catalog unreadable, rebuilding: %s", exc)

    resolved: dict[str, ResolvedModel] = {}
    for index, name in enumerate(wanted, start=1):
        source = source_for(name)
        result = resolve_one(api, source, hf_token)
        resolved[name] = result
        log.info(
            "[%2d/%d] %-34s %-9s repo=%-45s langs=%s",
            index, len(wanted), name, result.status, result.repo_id or "-",
            ",".join(result.languages) or "-",
        )
        event(
            "catalog.resolved", model=name, status=result.status, repo=result.repo_id,
            languages=",".join(result.languages), reason=result.reason[:200],
        )

    # Preserve rows the caller did not re-check, so a targeted recheck never
    # silently drops the rest of the catalog.
    merged: dict[str, dict] = dict(existing)
    for name, result in resolved.items():
        merged[name] = asdict(result)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(list(merged.values()), indent=1, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(out_path)

    counts: dict[str, int] = {}
    for item in merged.values():
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    log.info("catalog written to %s :: %s", out_path, counts)
    return resolved


def load_resolved(path: Optional[Path] = None) -> dict[str, ResolvedModel]:
    """Read the verified catalog; empty dict if the research pass has not run."""
    src = Path(path or OUTPUT_PATH)
    if not src.is_file():
        return {}
    out: dict[str, ResolvedModel] = {}
    for item in json.loads(src.read_text(encoding="utf-8")):
        out[item["name"]] = ResolvedModel(**item)
    return out


def documented_languages(path: Optional[Path] = None) -> dict[str, list[str]]:
    """slug -> verified language list, for feeding `axory.plan.build_plans`."""
    return {
        item.slug: item.languages
        for item in load_resolved(path).values()
        if item.status == STATUS_OK and item.languages
    }
