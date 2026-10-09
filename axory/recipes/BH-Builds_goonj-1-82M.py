"""goonj-1-82M — hand-written recipe.

A Kokoro-82M fine-tune for Hindi, Indian English and Hinglish with fifteen
baked-in persona voicepacks (`voices/*.pt`, standard Kokoro `[510, 1, 256]`
format). The checkpoint is stock `KModel` format, so it is driven through the
`kokoro` package's `KPipeline` with the fine-tuned model swapped in: that keeps
Kokoro's own G2P routing and chunking, and for Hindi (`lang_code="h"`) the G2P is
`misaki.espeak.EspeakG2P(language="hi")` — exactly the phonemiser the model card
says training used.

VOICES. All fifteen personas speak all three language modes (the prefix marks
the persona's primary training language), so all fifteen are offered for Hindi.
The pipeline rotates `voice_id` through `HINDI_VOICES`; "default" or an unknown
name (a reference-clip path, say) falls back to the first Hindi native.

ISOLATED ENV. `kokoro` pulls `misaki`, `spacy` models and its own torch pins;
several agents install into the shared venv at once during bring-up, so this
recipe keeps its dependencies to itself.

NOTE ON DATA: the model card says its training audio is synthetic (ElevenLabs
reference voices, bulk-synthesised with Fish S2-Pro). That makes it a
second-generation fake — still a distinct generator for detection purposes.
"""
# torch and a modern transformers first: left to itself, uv backtracks kokoro
# onto transformers 4.12, whose tokenizers needs a Rust compiler to build.
PIP_PACKAGES = ["torch", "transformers>=4.45", "kokoro>=0.9.4", "misaki[en]>=0.9.4",
                "espeakng-loader", "soundfile"]

ISOLATED_ENV = True
PYTHON_VERSION = "3.12"
SOURCE_CLONES: list = []

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000
_BASE_REPO = "hexgrad/Kokoro-82M"

HINDI_VOICES = [
    "hi_meera", "hi_ravi", "hi_shivani", "hi_atul", "bed_hindi",
    "en_aman", "en_ananya", "en_arjun", "en_dev", "en_divya",
    "en_kabir", "en_nisha", "en_priya", "en_sameer", "en_tara",
]

_UNSPECIFIED = {"", "auto", "default", "und", "unknown"}


class _Runtime:
    def __init__(self, repo, model, device):
        self.repo = repo
        self.model = model
        self.device = device
        self.pipelines = {}
        self.packs = {}

    def pipeline(self, lang_code):
        from kokoro import KPipeline

        if lang_code not in self.pipelines:
            self.pipelines[lang_code] = KPipeline(
                lang_code=lang_code, repo_id=_BASE_REPO, model=self.model,
                device=self.device,
            )
        return self.pipelines[lang_code]

    def pack(self, name):
        import torch
        from huggingface_hub import hf_hub_download

        if name not in self.packs:
            path = hf_hub_download(self.repo, f"voices/{name}.pt")
            self.packs[name] = torch.load(path, map_location="cpu", weights_only=True)
        return self.packs[name]


def load(hf_model_id: str, device: str):
    from huggingface_hub import hf_hub_download
    from kokoro import KModel

    target = "cuda" if str(device).startswith("cuda") else "cpu"
    model = KModel(
        repo_id=_BASE_REPO,
        config=hf_hub_download(hf_model_id, "config.json"),
        model=hf_hub_download(hf_model_id, "kokoro_hindi_final.pth"),
    ).to(target).eval()
    runtime = _Runtime(hf_model_id, model, target)
    runtime.pipeline("h")
    for name in HINDI_VOICES:
        runtime.pack(name)
    return runtime


def _voice(voice_id) -> str:
    name = str(voice_id or "").strip()
    return name if name in HINDI_VOICES else HINDI_VOICES[0]


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    requested = (language or "").strip().lower()
    code = "hi" if requested in _UNSPECIFIED else requested[:2]
    if code not in ("hi", "en"):
        raise RuntimeError(f"goonj-1-82M does not support language {language!r}")
    lang_code = "h" if code == "hi" else "a"

    pack = runtime.pack(_voice(voice_id))
    chunks = [
        audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        for _, _, audio in runtime.pipeline(lang_code)(text, voice=pack)
        if audio is not None
    ]
    if not chunks:
        raise RuntimeError("goonj produced no audio for this text")
    sf.write(out_wav, np.concatenate(chunks).astype("float32"), SAMPLE_RATE)
    return SAMPLE_RATE
