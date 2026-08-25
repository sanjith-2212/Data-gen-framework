"""Per-provider voice catalogues and their gender coding.

Every map here answers the same question for a different provider: which voice
names may we ask for, and is each one female or male? The pipeline encodes
gender as `voice_type`, where **0 = female and 1 = male**, and that convention
holds across every map in this file. `voice_planning.py` reads these maps to
split a sample budget evenly between genders.

Global variables:
    VALLEX_VOICE_MAP: VALL-E X speaker name -> voice_type.
    ELEVENLABS_VOICE_MAP: Display name -> (ElevenLabs voice id, voice_type).
        The id, not the name, is what the API needs.
    ELEVENLABS_MODEL_MAP: Friendly model alias -> ElevenLabs model id. Exists
        because `eleven_english_v1` is actually called `eleven_monolingual_v1`.
    ENGLISH_ACCENTS: Accent labels treated as English when filtering the live
        ElevenLabs voice list.
    BARK_VOICE_MAP: Bark `en_speaker_*` preset -> voice_type.
    DEEPGRAM_VOICE_MAP: Deepgram Aura-2 model name -> voice_type.
    KOKORO_VOICE_MAP: Kokoro-82M voice -> voice_type. Prefixes encode origin
        and gender: `af`/`am` American female/male, `bf`/`bm` British.
"""
from dotenv import load_dotenv
load_dotenv()
from typing import Dict,List,Tuple
VALLEX_VOICE_MAP: Dict[str, int] = {
    "dingzhen":    1,
    "paimon":      0,
    "en_male_1":   1,
    "en_male_2":   1,
    "en_female_1": 0,
    "en_female_2": 0,
    "zh_male_1":   1,
    "zh_female_1": 0,
    "ja_male_1":   1,
    "ja_female_1": 0,
}
from typing import Dict,Tuple,List
ELEVENLABS_VOICE_MAP: Dict[str, tuple] = {
    "Rachel": ("U9VgC8Xinl7nnNsyDd3J",0),
    "Vega":  ("pTX8uGyVgHCWLj6IkcbC", 0),   # female
    "bella":   ("hpp4J3VqNfWAUOO0d1Us", 0),   # female
    "Sonal":    ("NyZqLdjqUb8SpOUKIlWT", 0),   # female
    "Charlotte":    ("6fZce9LFNG3iEITDfqZZ", 0),   # female
    "Sophie ": ("V12Xei7RDWSEq1q5UpCd",0),
    "Luna": ("kHL7MFWSwpF69uhr0qwj",0),
    "Jane": ("RILOU7YmBhvwJGDGjNmP",0),
    "Catrina": ("76cdeHmjt4chnlZpcQKn",0),
    "Veronica": ("m3p6KEeXfVR68KjgMGgi",0),

    "adam":    ("pNInz6obpgDQGcFmaJgB", 1),   # male
    "Charlie":    ("IKne3meq5aSn9XLyUdCD", 1),   # male
    "Gaurav":  ("SXuKWBhKoIoAHKlf6Gt3", 1),   # male
    "sam":     ("hyfnu3H2biW7xNFFVMIa", 1),   # male
    "Jack": ("EtsjFhqOd0YWASYxlmIg",1),
    "Raj": ("wJ5MX7uuKXZwFqGdWM4N",1),
    "Tim": ("lDGeel1fnWlsSRjTLoXj",1),
    "Martin": ("nCe84PxV5ZGfX9uplQkn",1),
    "Ricky": ("Cp1aQHYvzMtKd32g2JPk",1),
    "Jose": ("sKTDlVG8kX7aLD9sGp9s",1),
}
 
ELEVENLABS_MODEL_MAP: Dict[str, str] = {
    "eleven_v3":              "eleven_v3",
    "eleven_multilingual_v2": "eleven_multilingual_v2",
    "eleven_flash_v2_5":      "eleven_flash_v2_5",
    "eleven_turbo_v2_5":      "eleven_turbo_v2_5",
    "eleven_english_v1":      "eleven_monolingual_v1",   
}
 
ENGLISH_ACCENTS = {
    "american", "british", "australian", "irish", "scottish",
    "indian",   "canadian", "south african", "new zealand",
    "nigerian", "singaporean", "caribbean",
}

def fetch_el_voices(
    api_key: str,
    english_only: bool = True,          
) -> Tuple[List[dict], List[dict]]:
    """Pull the account's live ElevenLabs voices, split by gender.

    Prefer this over ELEVENLABS_VOICE_MAP when the account's voice library
    matters, since the hardcoded map can drift from what the key can actually
    use. Voices with no gender label — or, when `english_only`, an accent
    outside ENGLISH_ACCENTS — are dropped.

    Returns:
        (female_voices, male_voices), each a list of dicts with `name`,
        `el_voice_id`, `voice_type`, and `accent`.
    """
    from elevenlabs.client import ElevenLabs as _ELClient
    client   = _ELClient(api_key=api_key)
    response = client.voices.get_all()
 
    female_voices: List[dict] = []
    male_voices:   List[dict] = []
    skipped_gender  = 0
    skipped_accent  = 0
 
    for v in response.voices:
        labels = v.labels or {}
        gender = labels.get("gender", "").strip().lower()
        accent = labels.get("accent", "unknown").strip().lower()
        if gender not in ("female", "male"):
            skipped_gender += 1
            continue
        if english_only and accent not in ENGLISH_ACCENTS:
            skipped_accent += 1
            continue
        entry = {
            "name":        v.name,
            "el_voice_id": v.voice_id,
            "voice_type":  0 if gender == "female" else 1,
            "accent":      accent,
        }
 
        if gender == "female":
            female_voices.append(entry)
        else:
            male_voices.append(entry) 
    return female_voices, male_voices

BARK_VOICE_MAP: Dict[str, int] = {
    "en_speaker_0": 1,   # male
    "en_speaker_1": 1,   # male
    "en_speaker_2": 1,   # male
    "en_speaker_3": 1,   # male
    "en_speaker_4": 1,   # male
    "en_speaker_5": 1,   # male
    "en_speaker_6": 1,   # male
    "en_speaker_7": 0,   # female
    "en_speaker_8": 1,   # male
    "en_speaker_9": 0,   # female
}

DEEPGRAM_VOICE_MAP: Dict[str, int] = {
    # ── Female (0) ────────────────────────────────────────────────────────────
    "aura-2-thalia-en":    0,   # American, clear/confident/energetic
    "aura-2-andromeda-en": 0,   # American, casual/expressive
    "aura-2-helena-en":    0,   # American, caring/friendly
    "aura-2-asteria-en":   0,   # American, knowledgeable/energetic
    "aura-2-selene-en":    0,   # American, calm/professional
    "aura-2-amalthea-en":  0,   # Filipino, engaging/cheerful
    "aura-2-luna-en":      0,   # American (*)
    "aura-2-callista-en":    0,   # American (*)
    "aura-2-aurora-en":    0,   # American (*)
    "aura-2-hera-en":      0,   # American (*)
    "aura-2-cordelia-en":   0,  
    "aura-2-delia-en":   0, 
    "aura-2-harmonia-en":   0, 
    "aura-2-hera-en":   0, 
    "aura-2-juno-en":   0, 
    
    # ── Male (1) ──────────────────────────────────────────────────────────────
    "aura-2-apollo-en":    1,   # American, confident/casual
    "aura-2-arcas-en":     1,   # American, natural/smooth
    "aura-2-aries-en":     1,   # American, warm/energetic
    "aura-2-atlas-en":     1,   # American (*)
    "aura-2-odysseus-en":     1,   # Irish accent (*)
    "aura-2-orion-en":     1,   # American (*)
    "aura-2-zeus-en":      1,   # American (*)
    "aura-2-draco-en":    1,   # American (*)
    "aura-2-hermes-en":   1,   # American (*)
    "aura-2-hyperion-en":       1,   # American (*)
    "aura-2-neptune-en":     1,   # American (*)
    "aura-2-orpheus-en":      1,   # American (*)
    "aura-2-pluto-en":    1,   # American (*)
    "aura-2-saturn-en":   1,   # American (*)
}

# Kokoro-82M English voices used by our local API (https://huggingface.co/hexgrad/Kokoro-82M)
# 0 = female, 1 = male
KOKORO_VOICE_MAP: Dict[str, int] = {
    "af_heart": 0,
    "af_bella": 0,
    "af_sarah": 0,
    "af_nicole": 0,
    "af_sky": 0,
    "am_adam": 1,
    "am_michael": 1,
    "am_fenrir": 1,
    "am_puck": 1,
    "bf_emma": 0,
    "bf_isabella": 0,
    "bm_george": 1,
    "bm_fable": 1,
}