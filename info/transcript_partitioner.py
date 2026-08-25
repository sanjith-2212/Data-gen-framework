#!/usr/bin/env python3
"""
Non-overlapping transcript partitioner for the 84-model synthetic audio run.

GUARANTEE: no two models ever draw the same sentence, by construction (not by hashing
or probabilistic dedup) -- every (language, register-source) pool has a single cursor
that only ever advances. Models are processed in a fixed order and each one claims the
next unclaimed slice of each pool it needs, then the cursor moves past it permanently.

REGISTER MIX (per model, so each model's OWN data is stylistically diverse too, not just
non-overlapping with other models):
    35% Wikipedia-style encyclopedic/factual
    25% Books/literary (Project Gutenberg style -- narrative prose)
    20% Conversational (OpenSubtitles-style dialogue)
    12% News (CC-News-style journalistic)
     8% Instructional (WikiHow-style how-to/procedural)

RECOMMENDED REAL CORPUS SOURCES (fetch these in your generation environment, which will
have network access this sandbox does not):
    - Wikipedia (per-language):     huggingface.co/datasets/wikimedia/wikipedia
    - Common Voice sentences:       huggingface.co/datasets/mozilla-foundation/common_voice_17_0
                                     (also a great source of short factual sentences already
                                     vetted for TTS/ASR use, broadest language coverage of any
                                     source here -- use as a 2nd encyclopedic-adjacent pool if
                                     Wikipedia coverage is thin for a language)
    - Project Gutenberg:            huggingface.co/datasets/manu/project_gutenberg  (English +
                                     several European languages; public domain)
    - OpenSubtitles (OPUS):         huggingface.co/datasets/open_subtitles  (very broad language
                                     coverage, casual/conversational register)
    - CC-News / multilingual news:  huggingface.co/datasets/cc_news (English); for other
                                     languages use huggingface.co/datasets/intfloat/multilingual_cc_news
                                     or a per-language news corpus
    - WikiHow:                      huggingface.co/datasets/gursi26/wikihow-cleaned (English-
                                     centric; for other languages fall back to more Wikipedia/
                                     Common-Voice share in the mix)

WORD BUDGET: 150 words/minute average TTS speaking rate -> words_needed = hours * 9000.

LANGUAGE RESOLUTION: this script auto-assigns each model N languages (N = the model's
"languages" count from the GPU-planning workbook) from RANKED_LANGUAGES below, in rank
order, UNLESS you override with the model's real supported-language list from its own
README (recommended before actually generating -- the auto-assignment is a reasonable
default, not a substitute for checking each model's actual documented languages).
"""
import json, math, hashlib

WORDS_PER_MINUTE = 150
REGISTER_MIX = [
    ("wikipedia", 0.35),
    ("books", 0.25),
    ("conversational", 0.20),
    ("news", 0.12),
    ("instructional", 0.08),
]

# Ranked by rough global resource-availability / speaker population, used only to
# auto-assign N languages per model when the model's own docs aren't consulted yet.
RANKED_LANGUAGES = [
    "en", "zh", "es", "hi", "ar", "fr", "bn", "pt", "ru", "ur",
    "id", "de", "ja", "sw", "mr", "te", "tr", "ta", "vi", "ko",
    "it", "fa", "gu", "pl", "uk", "kn", "ml", "th", "my", "nl",
    "pa", "ro", "el", "cs", "hu", "sv", "he", "fi", "da", "no",
]

def words_needed(hours):
    return math.ceil(hours * 60 * WORDS_PER_MINUTE)

class PoolCursor:
    """One cursor per (language, register). Only ever advances -- this is what makes
    the no-overlap guarantee structural rather than probabilistic."""
    def __init__(self):
        self.cursor = {}  # (lang, register) -> next free word index

    def claim(self, lang, register, n_words):
        key = (lang, register)
        start = self.cursor.get(key, 0)
        end = start + n_words
        self.cursor[key] = end
        return start, end

def assign_languages(model_name, n_languages):
    """Deterministic language set per model: hash the name to pick a rotation offset
    into RANKED_LANGUAGES, so different models with the same N don't all get identical
    language sets (adds cross-model variety even before considering real per-model docs)."""
    n_languages = max(1, min(n_languages, len(RANKED_LANGUAGES)))
    h = int(hashlib.sha256(model_name.encode()).hexdigest(), 16)
    offset = h % len(RANKED_LANGUAGES)
    rotated = RANKED_LANGUAGES[offset:] + RANKED_LANGUAGES[:offset]
    return rotated[:n_languages]

def build_manifest(allocation_rows, seed_order=None):
    """allocation_rows: list of dicts with at least {name, hours, languages}.
    Returns a manifest: one entry per (model, language, register) claim, with the
    word budget and the [start,end) slice each model owns in that pool -- guaranteed
    disjoint from every other model's slice in the same pool."""
    pools = PoolCursor()
    manifest = []
    order = allocation_rows if seed_order is None else seed_order
    for row in order:
        name = row["name"]
        hrs = row["hours"]
        n_lang = row["languages"]
        langs = assign_languages(name, n_lang)
        total_words = words_needed(hrs)
        words_per_lang = math.ceil(total_words / len(langs))
        for lang in langs:
            for register, frac in REGISTER_MIX:
                n_words = max(1, round(words_per_lang * frac))
                start, end = pools.claim(lang, register, n_words)
                manifest.append({
                    "model": name, "language": lang, "register": register,
                    "word_start": start, "word_end": end, "word_count": n_words,
                })
    return manifest

def verify_no_overlap(manifest):
    """Structural proof check: for every (language,register) pool, no two models'
    [start,end) ranges may overlap."""
    by_pool = {}
    for m in manifest:
        key = (m["language"], m["register"])
        by_pool.setdefault(key, []).append((m["word_start"], m["word_end"], m["model"]))
    violations = []
    for key, ranges in by_pool.items():
        ranges.sort()
        for i in range(1, len(ranges)):
            prev_end = ranges[i-1][1]
            cur_start = ranges[i][0]
            if cur_start < prev_end:
                violations.append((key, ranges[i-1], ranges[i]))
    return violations

if __name__ == "__main__":
    with open("/tmp/gpu_planning_v3/allocation.json") as f:
        alloc = json.load(f)
    rows = [{"name": r["name"], "hours": r["hours"], "languages": r["languages"]} for r in alloc]
    manifest = build_manifest(rows)
    violations = verify_no_overlap(manifest)
    print(f"Manifest entries: {len(manifest)}")
    print(f"Overlap violations: {len(violations)}  (must be 0)")
    total_words = sum(m["word_count"] for m in manifest)
    print(f"Total words claimed across all models/languages/registers: {total_words:,}")
    with open("/tmp/gpu_planning_v3/transcript_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("Saved transcript_manifest.json")
    # Show a sample for 3 models
    seen = set()
    shown = 0
    for m in manifest:
        if m["model"] not in seen:
            seen.add(m["model"])
            shown += 1
            print(f"\n{m['model']}:")
        if shown <= 3:
            print(f"  lang={m['language']:3s} register={m['register']:14s} words={m['word_count']:6d} range=[{m['word_start']},{m['word_end']})")
