"""Maya1 — a 3B Llama that emits SNAC codes, voiced by a written description.

No reference clip and no preset embeddings: the speaker is a sentence. The
prompt is `<description="...">` followed by the text, and the model answers
with SNAC audio tokens packed seven to a frame, which a 24 kHz SNAC decoder
turns back into a waveform. That makes this the catalog's only `voice="prompt"`
row, and it is why it needs a fixed cast of descriptions rather than a voices
file (see `_DESCRIPTIONS`).

WHY vLLM AND NOT `transformers`. The model card's quick start uses
`AutoModelForCausalLM.generate`, and it works — but every clip is a 2048-token
autoregressive decode, which is the one shape vLLM is unambiguously better at,
and the sheet lists this row for the vLLM fast path. Prefix caching pays here
in particular: the description is a fixed prefix shared by every clip that
draws the same voice, so all but the first pay nothing to re-encode it.

WHAT WENT WRONG THE FIRST TIME. The resolver's generic attempt died with

    ValidationError: 1 validation error for ModelConfig
    seed  Input should be a valid integer [input_value=None]

— vLLM 0.26's `ModelConfig.seed` is a plain `int`, and the caller left it None.
`load()` passes an explicit `seed`, so the engine is deterministic per worker
and the field is never None. Per-clip variation comes from `SamplingParams`.

SNAC IS SEPARATE, AND STAYS ON THE GPU. `hubertsiuzdak/snac_24khz` is a 20 MB
codec loaded outside the engine. Its decode is milliseconds against a decode
that takes seconds, so it shares the card rather than getting one of its own,
and vLLM's memory fraction is left with room for it.

EMOTION TAGS ARE NOT USED. The model understands `<laugh>`, `<sigh>`,
`<whisper>` and about twenty more inline. Inserting them would mean editing
scraped transcripts into something the source never said, and the metadata's
text column has to match what was spoken. The descriptions carry tone instead.

THE FIRST 2048 SAMPLES ARE DROPPED, as in the model card: the SNAC decoder's
receptive field has not filled yet and they are a warm-up transient, not
speech.

en only.
"""
PIP_PACKAGES = [
    # vLLM pins torch==2.11.0, whose PyPI wheel already carries sm_120, so
    # `repair_torch_for_host` correctly leaves it alone — important, because
    # replacing torch under vLLM would orphan its compiled `_C` extension.
    "vllm==0.26.0",
    "snac>=1.2.1",
    "soundfile",
    "numpy",
    "einops",
    # flashinfer builds kernels on first use with ninja + nvcc; nvcc is on the
    # host, ninja is not, and its absence surfaces as a bare FileNotFoundError
    # from inside an engine-core subprocess. Belt and braces with the sampler
    # override in `load`.
    "ninja",
]

ISOLATED_ENV = True

PYTHON_VERSION = "3.12"

SOURCE_CLONES = []


import hashlib
import os
import sys

_WEIGHTS_REPO = "maya-research/maya1"
_SNAC_REPO = "hubertsiuzdak/snac_24khz"

_SAMPLE_RATE = 24000

_SUPPORTED = {"en"}
_UNSPECIFIED = {"", "auto", "default", "und", "unknown", "none"}
_PROBE_LANGUAGE = "en"

# Special ids, from the model card. They are not in `special_tokens_map.json`
# under names that can be looked up, so they are literals there and here.
_SOH_ID = 128259
_EOH_ID = 128260
_SOA_ID = 128261
_TEXT_EOT_ID = 128009
_CODE_START_TOKEN_ID = 128257
_CODE_END_TOKEN_ID = 128258
_CODE_TOKEN_OFFSET = 128266
_SNAC_MIN_ID = 128266
_SNAC_MAX_ID = 156937
_SNAC_TOKENS_PER_FRAME = 7

# Upstream's generation settings.
_TEMPERATURE = 0.4
_TOP_P = 0.9
_REPETITION_PENALTY = 1.1
_MAX_NEW_TOKENS = 2048
_MIN_NEW_TOKENS = 28          # four SNAC frames
_WARMUP_SAMPLES = 2048

# Ceiling for `synthesize_batch`, and the top rung of the smoke ladder. vLLM
# schedules continuously, so this is not a hard limit on concurrency inside the
# engine — it is how many clips one call is allowed to hold, and 32 is where the
# engine's own default `max_num_seqs` stops adding sequences to a step.
MAX_BATCH = 32

# The cast. A voice here is a sentence, so the "speakers" of this row are these
# strings — the same role a voices file plays for a preset model, written out
# because there is no file to read. Ten of them, spread across gender, age,
# accent, timbre and pacing so the row does not deliver one voice in ten
# thousand clips, and phrased in the model card's own house style. Fixed
# content, not generated text: they describe speakers, and none of them reaches
# the metadata's text column.
_DESCRIPTIONS = (
    "Realistic male voice in their 30s with an American accent. Normal pitch, "
    "warm timbre, conversational pacing.",
    "Realistic female voice in their 20s with an American accent. Slightly "
    "high pitch, bright timbre, clear diction, natural pacing.",
    "Realistic male voice in their 50s with a British accent. Low pitch, "
    "resonant timbre, measured pacing, calm tone.",
    "Realistic female voice in their 40s with a British accent. Normal pitch, "
    "smooth timbre, articulate delivery, steady pacing.",
    "Realistic male voice in their 20s with an Australian accent. Normal "
    "pitch, light timbre, relaxed conversational pacing.",
    "Realistic female voice in their 30s with a Scottish accent. Normal pitch, "
    "warm timbre, friendly tone, unhurried pacing.",
    "Realistic male voice in their 40s with an Irish accent. Low pitch, "
    "gravelly timbre, storytelling pacing.",
    "Realistic female voice in their 50s with an American accent. Low pitch, "
    "rich timbre, authoritative tone, deliberate pacing.",
    "Realistic male voice in their 60s with an American accent. Low pitch, "
    "weathered timbre, slow and reflective pacing.",
    "Realistic female voice in their 20s with a Canadian accent. Normal pitch, "
    "airy timbre, upbeat tone, quick pacing.",
)


class _Runtime:
    def __init__(self, engine, tokenizer, snac, prefix, sampling_cls):
        self.engine = engine
        self.tokenizer = tokenizer
        self.snac = snac
        # `(soh, bos)` and `(eot, eoh, soa, sos)` as decoded strings, built once.
        self.prefix, self.suffix = prefix
        self.sampling_cls = sampling_cls
        self.rate = _SAMPLE_RATE


def load(hf_model_id: str, device: str):
    import torch

    torch.backends.mkldnn.enabled = False

    repo = (hf_model_id or "").strip() or _WEIGHTS_REPO

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    venv_bin = os.path.dirname(sys.executable)
    if venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")

    from snac import SNAC
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(repo)

    engine = LLM(
        model=repo,
        dtype="bfloat16",
        # An explicit int: vLLM 0.26 rejects None here, which is what the
        # resolver's generic attempt tripped over.
        seed=0,
        # Room left on the card for the SNAC decoder and for a second instance
        # if the parallelism ladder finds one fits.
        gpu_memory_utilization=0.42,
        # The prompt is a description plus one clip's text; 2048 generated
        # tokens on top of that fits comfortably.
        max_model_len=4096,
        # Every clip sharing a description shares its prefix.
        enable_prefix_caching=True,
    )

    target = "cpu" if str(device).startswith("cpu") else "cuda"
    snac = SNAC.from_pretrained(_SNAC_REPO).eval().to(target)

    soh = tokenizer.decode([_SOH_ID])
    eoh = tokenizer.decode([_EOH_ID])
    soa = tokenizer.decode([_SOA_ID])
    sos = tokenizer.decode([_CODE_START_TOKEN_ID])
    eot = tokenizer.decode([_TEXT_EOT_ID])
    prefix = (soh + (tokenizer.bos_token or ""), eot + eoh + soa + sos)

    return _Runtime(engine, tokenizer, snac, prefix, SamplingParams)


def _description_for(text: str, voice_id: str) -> str:
    """The voice to speak in.

    An explicit `voice_id` is honoured two ways: as one of the descriptions
    below, or as an index into them. Anything else — including the reference
    clip path a cloning row would get — falls back to a hash of the text, so a
    resume, a retry and a re-run all give the same clip the same voice.
    """
    wanted = (voice_id or "").strip()
    if wanted and wanted.lower() not in _UNSPECIFIED:
        if wanted in _DESCRIPTIONS:
            return wanted
        if wanted.isdigit() and int(wanted) < len(_DESCRIPTIONS):
            return _DESCRIPTIONS[int(wanted)]
        if os.path.exists(wanted):
            print(f"  [maya1] ignoring reference {os.path.basename(wanted)}: "
                  "Maya1 designs a voice from a written description, it does "
                  "not clone")
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return _DESCRIPTIONS[digest[0] % len(_DESCRIPTIONS)]


def _unpack_snac(tokens: list) -> list:
    """Seven-token frames back into SNAC's three hierarchical levels."""
    frames = len(tokens) // _SNAC_TOKENS_PER_FRAME
    tokens = tokens[: frames * _SNAC_TOKENS_PER_FRAME]
    l1, l2, l3 = [], [], []
    for index in range(frames):
        slots = tokens[index * 7:(index + 1) * 7]
        l1.append((slots[0] - _CODE_TOKEN_OFFSET) % 4096)
        l2.extend([(slots[1] - _CODE_TOKEN_OFFSET) % 4096,
                   (slots[4] - _CODE_TOKEN_OFFSET) % 4096])
        l3.extend([(slots[2] - _CODE_TOKEN_OFFSET) % 4096,
                   (slots[3] - _CODE_TOKEN_OFFSET) % 4096,
                   (slots[5] - _CODE_TOKEN_OFFSET) % 4096,
                   (slots[6] - _CODE_TOKEN_OFFSET) % 4096])
    return [l1, l2, l3]


def _prompt_and_params(runtime, text: str, voice_id: str, language: str):
    """(prompt string, SamplingParams) for one utterance."""
    code = (language or "").strip().lower()
    if code in _UNSPECIFIED:
        code = _PROBE_LANGUAGE
    if code not in _SUPPORTED:
        raise RuntimeError(f"Maya1 is English only; asked for {language!r}")

    body = (text or "").strip()
    if not body:
        raise RuntimeError("Maya1 was handed empty text")

    description = _description_for(body, voice_id)
    head, tail = runtime.prefix, runtime.suffix
    prompt = f'{head}<description="{description}"> {body}{tail}'

    params = runtime.sampling_cls(
        temperature=_TEMPERATURE,
        top_p=_TOP_P,
        repetition_penalty=_REPETITION_PENALTY,
        max_tokens=_MAX_NEW_TOKENS,
        min_tokens=_MIN_NEW_TOKENS,
        stop_token_ids=[_CODE_END_TOKEN_ID],
        # Reproducible across resumes and retries, and per request rather than
        # per call — which is why batching costs nothing here: vLLM seeds each
        # sequence from its own params, so a clip sounds the same whether it was
        # generated alone or sixteen at a time.
        seed=int.from_bytes(hashlib.sha1(body.encode("utf-8")).digest()[:4], "big"),
        # The output is audio codes; rendering them as text costs time and is
        # never read.
        detokenize=False,
    )
    return prompt, params


def _decode(runtime, output, chars: int, out_wav: str) -> None:
    """One completion -> one file, or a raised error saying what was missing."""
    import numpy as np
    import soundfile as sf
    import torch

    if not output.outputs:
        raise RuntimeError("Maya1 returned no completion")

    generated = list(output.outputs[0].token_ids)
    if _CODE_END_TOKEN_ID in generated:
        generated = generated[:generated.index(_CODE_END_TOKEN_ID)]
    codes = [tid for tid in generated if _SNAC_MIN_ID <= tid <= _SNAC_MAX_ID]
    if len(codes) < _SNAC_TOKENS_PER_FRAME:
        raise RuntimeError(
            f"Maya1 emitted {len(codes)} SNAC tokens for {chars} characters — "
            "not even one frame"
        )

    levels = _unpack_snac(codes)
    device = next(runtime.snac.parameters()).device
    tensors = [torch.tensor(level, dtype=torch.long, device=device).unsqueeze(0)
               for level in levels]

    with torch.inference_mode():
        quantised = runtime.snac.quantizer.from_codes(tensors)
        audio = runtime.snac.decoder(quantised)[0, 0].float().cpu().numpy()

    if audio.size > _WARMUP_SAMPLES:
        audio = audio[_WARMUP_SAMPLES:]
    samples = np.asarray(audio, dtype=np.float32)
    if samples.size < runtime.rate // 20:
        raise RuntimeError(
            f"Maya1 decoded {samples.size} samples for {chars} characters"
        )

    sf.write(out_wav, samples, runtime.rate)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError("Maya1 wrote no usable audio")


def synthesize(runtime, text: str, out_wav: str, *, voice_id: str = "default",
               language: str = "Auto") -> int:
    prompt, params = _prompt_and_params(runtime, text, voice_id, language)
    outputs = runtime.engine.generate([prompt], params, use_tqdm=False)
    if not outputs:
        raise RuntimeError("Maya1 returned no completion")
    _decode(runtime, outputs[0], len(text.strip()), out_wav)
    return runtime.rate


def synthesize_batch(runtime, texts, out_wavs, *, voice_ids=None, languages=None):
    """Submit every prompt to the engine at once, then decode SNAC one by one.

    The SNAC decoder is left as a loop: it is a small convolutional vocoder
    running on sequences of different lengths, and it is not where the time
    goes — the 3B autoregressive decode in front of it is, and that is what the
    single `generate` call parallelises.

    A prompt that could not be built, or a completion with no usable codes,
    costs its own clip. Only a call in which nothing came out raises.
    """
    texts = list(texts)
    out_wavs = list(out_wavs)
    voices = list(voice_ids or ["default"] * len(texts))
    langs = list(languages or ["Auto"] * len(texts))

    rates = [None] * len(texts)
    first_error = ""
    prompts, params, slots = [], [], []
    for index, text in enumerate(texts):
        try:
            prompt, param = _prompt_and_params(
                runtime, text, voices[index], langs[index]
            )
        except Exception as exc:
            first_error = first_error or f"{type(exc).__name__}: {exc}"
            continue
        prompts.append(prompt)
        params.append(param)
        # The engine returns outputs in submission order, so a skipped text
        # must not be allowed to shift the alignment.
        slots.append(index)

    if prompts:
        outputs = runtime.engine.generate(prompts, params, use_tqdm=False)
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f"Maya1 returned {len(outputs)} completions for {len(prompts)} "
                "prompts"
            )
        for output, index in zip(outputs, slots):
            try:
                _decode(runtime, output, len(texts[index].strip()),
                        out_wavs[index])
                rates[index] = runtime.rate
            except Exception as exc:
                first_error = first_error or f"{type(exc).__name__}: {exc}"

    if not any(rates):
        raise RuntimeError(first_error or "Maya1 produced no audio")
    return rates
