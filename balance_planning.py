"""Sample quotas per language for TTS and bonafide planning.

Brief §4: balance by number of samples per TTS model and per language.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence


def parse_languages(languages: Optional[Sequence[str] | str]) -> List[str]:
    """Normalize CLI `--languages en,hi` into a deduped list."""
    if not languages:
        return ["en"]
    if isinstance(languages, str):
        parts = [p.strip().lower() for p in languages.replace(";", ",").split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in languages if str(p).strip()]
    if not parts:
        return ["en"]
    seen: set[str] = set()
    out: List[str] = []
    for code in parts:
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def balance_plan(
    total_samples: int,
    languages: Sequence[str],
    *,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, int]:
    """Split `total_samples` across languages as evenly as possible.

    When weights are provided they are normalized; otherwise each language gets
    an equal share with remainder distributed in list order.
    """
    langs = list(languages) or ["en"]
    n = max(0, int(total_samples))
    if n == 0:
        return {lang: 0 for lang in langs}
    if len(langs) == 1:
        return {langs[0]: n}

    if weights:
        w = {lang: max(0.0, float(weights.get(lang, 0.0))) for lang in langs}
        total_w = sum(w.values()) or len(langs)
        if total_w == 0:
            w = {lang: 1.0 for lang in langs}
            total_w = float(len(langs))
        raw = {lang: n * w[lang] / total_w for lang in langs}
        quotas = {lang: int(raw[lang]) for lang in langs}
        remainder = n - sum(quotas.values())
        order = sorted(langs, key=lambda lang: raw[lang] - quotas[lang], reverse=True)
        for i in range(remainder):
            quotas[order[i % len(order)]] += 1
        return quotas

    base, extra = divmod(n, len(langs))
    return {lang: base + (1 if i < extra else 0) for i, lang in enumerate(langs)}


def interleave_by_language(items_by_lang: Dict[str, List]) -> List:
    """Round-robin merge per-language lists preserving within-language order."""
    langs = [lang for lang, items in items_by_lang.items() if items]
    if not langs:
        return []
    out: List = []
    indices = {lang: 0 for lang in langs}
    while True:
        progressed = False
        for lang in langs:
            idx = indices[lang]
            if idx < len(items_by_lang[lang]):
                out.append(items_by_lang[lang][idx])
                indices[lang] = idx + 1
                progressed = True
        if not progressed:
            break
    return out
