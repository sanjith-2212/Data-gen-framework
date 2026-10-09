"""indic-speak (Bodhan AI) — hand-written recipe.

A Llama-3.2-3B Orpheus-style LM over SNAC-24kHz codes (audio tokens
`<|snac_0|>`.. at id 128266, seven per frame, the usual 0 | 1,4 | 2,3,5,6
fan-out), decoded not by SNAC's own decoder but by a fine-tuned Vocos that
maps SNAC's quantised latent z_q to 24 kHz audio (`vocos/` in the repo).

PROMPT, from the repo's `inference.py` / model card:

    <|start_of_human|><|begin_of_text|><|speaker>{name}<speaker|>\\n{text}
    <|eot_id|><|end_of_human|><|start_of_ai|><|start_of_speech|>

(an optional `<|style>..<style|>` block is not used). Generation stops at
`<|end_of_speech|>` (128258) — the same ids the shared Orpheus helper uses —
so batching is `axory.recipe_support.snac_lm`'s left-padded generate with the
`<|pad|>` (128263) token. Only the numbering check (this tokenizer has no
`<custom_token_N>` names) and the decoder (Vocos on z_q) are overridden.

Sampling: the card's production config, T=0.6, top_p=0.9, rep. penalty 1.2.

VOICES. The card lists `Amit` (male) and `Kavya` (female) as the Hindi
speakers and says every voice speaks every language (95 names in all; the
English list repeats the 44 studio artists). Measured on Hindi text, unlike
snorTTS the cross-lingual voices do NOT collapse: all 51 distinct names
(44 Rasa studio voices + 7 Bhili) read Hindi intelligibly (Whisper CER
0.00-0.20, median ~0.06; the Bhili ones and Gwrbw/Sansuma/Ishfaq/Sravani are
the weakest at 0.15-0.20), cover 108-282 Hz median pitch, and no pair exceeds
ECAPA cosine 0.76 — so all are listed, native Hindi first.
Needs transformers>=5 (tokenizer_class TokenizersBackend).
"""
PIP_PACKAGES = ["snac", "torch", "transformers>=5", "soundfile", "numpy", "huggingface_hub"]

# Native Hindi pair first ("default" -> Amit), then the other 42 Rasa studio
# voices, then the 7 Bhili voices. All 51 measured on Hindi text.
HINDI_VOICES = [
    "Amit", "Kavya",
    "Prastuti", "Ankur", "Ishita", "Sourav", "Gwrbw", "Sansuma", "Preeti", "Sham",
    "Dhara", "Parth", "Deepika", "Adarsh", "Zoon", "Ishfaq", "Anjali", "Sandeep",
    "Vaidehi", "Madhukar", "Lakshmi", "Kiran", "Thoibi", "Chaoba", "Anagha", "Chinmay",
    "Srijana", "Sagar", "Itishree", "Akash", "Kaur", "Manpreet", "Bharati", "Aryaman",
    "Phulmani", "Sibu", "Moomal", "Rano", "Anitha", "Arun", "Sravani", "Vamsi",
    "Saba", "Zaid",
    "Bhima", "Dhulji", "Govind", "Jhamku", "Kanku", "Sarju", "Tantya",
]

_SAMPLING = dict(temperature=0.6, top_p=0.9, repetition_penalty=1.2)
MAX_BATCH = 32


def _load_vocos(repo: str, device: str):
    import importlib
    import importlib.util
    import os
    import sys

    from huggingface_hub import hf_hub_download

    ckpt = hf_hub_download(repo, "vocos/best.pt")
    for name in ("__init__.py", "model.py", "load.py"):
        hf_hub_download(repo, f"vocos/{name}")
    pkg_dir = os.path.dirname(ckpt)
    # A private package name: the pip `vocos` package may be installed too.
    pkg = "_bodhan_indic_speak_vocos"
    if pkg not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg, os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir])
        module = importlib.util.module_from_spec(spec)
        sys.modules[pkg] = module
        spec.loader.exec_module(module)
    load_mod = importlib.import_module(f"{pkg}.load")
    return load_mod.load_vocos(ckpt, device=device)


def _make_lm(repo: str, device: str):
    from axory.recipe_support import snac_lm

    class _IndicSpeakLM(snac_lm.SnacLM):
        def _check_numbering(self) -> None:
            tid = self.tokenizer.convert_tokens_to_ids
            expected = {"<|snac_0|>": snac_lm.AUDIO_BASE, "<|end_of_speech|>": snac_lm.END_OF_SPEECH,
                        "<|pad|>": snac_lm.PAD_ID}
            for token, want in expected.items():
                if tid(token) != want:
                    raise RuntimeError(f"unexpected token numbering in {self.repo}: "
                                       f"{token} is {tid(token)}, not {want}")

        def decode(self, codes):
            import torch

            level0, level1, level2 = [], [], []
            for base in range(0, len(codes), snac_lm.FRAME):
                level0.append(codes[base])
                level1.extend((codes[base + 1], codes[base + 4]))
                level2.extend((codes[base + 2], codes[base + 3], codes[base + 5], codes[base + 6]))
            hierarchy = [torch.tensor([lvl], dtype=torch.long, device=self.device)
                         for lvl in (level0, level1, level2)]
            with torch.inference_mode():
                z_q = self.snac.quantizer.from_codes(hierarchy)
                wav = self.vocos(z_q.float())
            return wav[0, 0].clamp(-1, 1).float().cpu().numpy()

    lm = _IndicSpeakLM(repo, device)
    lm.vocos = _load_vocos(repo, lm.device)
    return lm


class _Runtime:
    def __init__(self, lm):
        self.lm = lm
        tid = lm.tokenizer.convert_tokens_to_ids
        self._head = [tid("<|start_of_human|>"), lm.tokenizer.bos_token_id, tid("<|speaker>")]
        self._mid = [tid("<speaker|>")] + lm.encode("\n")
        self._tail = [tid("<|eot_id|>"), tid("<|end_of_human|>"), tid("<|start_of_ai|>"),
                      tid("<|start_of_speech|>")]

    def prompt(self, text: str, speaker: str) -> list:
        return (self._head + self.lm.encode(speaker) + self._mid + self.lm.encode(text.strip())
                + self._tail)


def load(hf_model_id: str, device: str):
    return _Runtime(_make_lm(hf_model_id or "bodhan-ai/indic-speak", device))


def _check_language(language: str) -> None:
    code = (language or "").strip().lower().split("-")[0]
    if code not in {"", "auto", "default", "hi"}:
        raise RuntimeError(f"this recipe drives indic-speak for Hindi only, not {language!r}")


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids, languages) -> list:
    from axory.recipe_support.snac_lm import run_batch

    for language in languages or []:
        _check_language(language)
    return run_batch(runtime.lm, runtime.prompt, list(texts), list(out_wavs),
                     list(voice_ids), HINDI_VOICES, **_SAMPLING)


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    rate = synthesize_batch(runtime, [text], [out_wav], voice_ids=[voice_id],
                            languages=[language])[0]
    if rate is None:
        raise RuntimeError("indic-speak produced no audio for this text")
    return rate
