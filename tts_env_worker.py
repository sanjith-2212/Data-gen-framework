"""Recipe host process — runs *inside* a per-model isolated venv.

Speaks newline-delimited JSON on stdin/stdout so the parent can keep one model
loaded across many synthesis calls:

    -> {"cmd": "load"}                       <- {"ok": true, "batch": false}
    -> {"cmd": "synth", "text": ..., ...}    <- {"ok": true, "sample_rate": 44100}
    -> {"cmd": "synth_batch", "items": [..]} <- {"ok": true, "sample_rates": [44100, ...]}
    -> {"cmd": "exit"}                       <- {"ok": true}

`synth_batch` is only offered by recipes that define a module-level
`synthesize_batch`; the `load` reply says which those are, so the parent never
has to guess. It exists because a Python loop over `synthesize` keeps the GPU
idle between utterances — for the autoregressive models that is most of the
wall clock — while one `generate()` over a padded batch of N texts costs barely
more than one text. Recipes without it are unaffected: the parent loops over
`synth` exactly as before.

Model code prints freely, so the protocol channel is the *original* stdout while
sys.stdout is rebound to stderr for everything else.

Global variables:
    _CHANNEL: The real stdout, captured before the rebind. Protocol replies go
        here and nowhere else; anything a model prints lands on stderr and
        reaches the parent's console without corrupting the JSON stream.

This module defines no classes.
"""
from __future__ import annotations

import builtins
import json
import os
import runpy
import sys
import traceback

_CHANNEL = sys.stdout
sys.stdout = sys.stderr

# The protocol channel, moved off file descriptor 0 so that fd 0 can be pointed
# at /dev/null for everyone else. A recipe — and especially a generated one —
# shells out: `unzip`, `pip`, `git`, `apt`. Every one of those inherits fd 0,
# and any one of them that decides to ask a question then blocks on the
# protocol pipe forever. That is not hypothetical: resolve pass 3 spent
# seventeen minutes with a CosyVoice recipe's `os.system("unzip resource.zip")`
# waiting on a "replace resource/...? [y]es" prompt, and would have spent an
# hour if the load timeout had not been there. With fd 0 on /dev/null the
# prompt gets EOF and the child gives up immediately.
_PROTOCOL_STDIN = sys.stdin
try:
    _STDIN = os.fdopen(os.dup(0), "r", encoding="utf-8", errors="replace")
    _DEVNULL = os.open(os.devnull, os.O_RDONLY)
    os.dup2(_DEVNULL, 0)
    os.close(_DEVNULL)
    sys.stdin = _STDIN
except OSError:
    # No usable stdin (a parent that closed it). The read loop below will see
    # EOF and exit, which is the correct behaviour anyway.
    pass

_TRUST_PROMPT = ("custom code", "trust_remote_code", "run the custom")


def _no_interactive_input(prompt: object = "") -> str:
    """Answer prompts without touching stdin, which here is the protocol.

    transformers calls `input()` when a repo carries custom code and the caller
    did not pass `trust_remote_code`. In this process that blocks for the
    library's timeout and then swallows a line of protocol JSON, so the parent
    sees a reply to the wrong command for the rest of the session. Trust
    questions get "y" — a recipe only reaches this worker because the solver
    already decided to run the repo's code — and anything else fails loudly.

    Duplicated from `axory.runners.worker` on purpose: this file executes inside
    a per-model isolated virtualenv where axory is not installed.
    """
    text = str(prompt).lower()
    if any(marker in text for marker in _TRUST_PROMPT):
        return "y"
    raise EOFError("recipe host is non-interactive; stdin is the protocol channel")


builtins.input = _no_interactive_input


def _disable_broken_cpu_convolution() -> None:
    """Turn off oneDNN, whose convolution kernels SIGFPE on this machine.

    `torch.nn.Conv1d` with 128 or more channels dies with a divide error inside
    `libtorch_cpu.so` on this host (AMD EPYC 9555, Zen 5) for every oneDNN ISA
    above SSE4.1. A recipe whose vocoder runs on CPU would take this process
    down with a signal, and the parent can only see that as a crash.

    Duplicated from `axory.runners.worker` for the same reason as the input
    guard above: this file runs inside a per-model virtualenv where axory is
    not installed. The venv usually inherits the shared torch, so it usually
    inherits the bug; when it has its own, the flag is harmless.
    """
    try:
        import torch
    except ImportError:
        return
    torch.backends.mkldnn.enabled = False


def _restore_torchaudio_decoders() -> None:
    """Give `torchaudio.load`/`save` back to soundfile when torchcodec is absent.

    torchaudio 2.9 retired its own decoders: `load` forwards to
    `load_with_torchcodec` and raises `ImportError: TorchCodec is required` if
    that package is not installed — even when the caller explicitly asks for
    `backend='soundfile'`. The shared venv has torchcodec, so nothing noticed;
    an isolated venv resolves whatever torchaudio pip picks and does not, so
    every model whose upstream code reads its reference clip through torchaudio
    fails on the first synthesis. Resolve pass 3 lost CosyVoice2 to exactly
    this.

    Adding `torchcodec` to each recipe's `PIP_PACKAGES` is the upstream answer
    and the wrong one here: it ships compiled ops linked against one exact
    torch build, and `tts_env.repair_torch_for_host` replaces torch in this
    venv afterwards to get an sm_120 wheel. A shim over soundfile has no ABI to
    break. The wholesale replacement happens only when torchcodec really is
    missing, so an env that has it keeps the supported path — with one
    exception, below.

    That exception is writing to a file object. torchcodec's encoder can only
    open a real path: handed a `BytesIO` it fails with "Couldn't allocate
    AVFormatContext ... check the desired extension?", because it picks the
    container from the filename it does not have. torchaudio's own writer
    accepted file objects with an explicit `format=`, and upstream code relies
    on it — Step-Audio's tokenizer round-trips every reference clip through a
    `BytesIO` to hand it to the ASR encoder. So when torchcodec is present,
    `save` is still wrapped, and only file-object destinations divert to
    soundfile.
    """
    try:
        import torch
        import torchaudio
    except ImportError:
        return
    try:
        import soundfile as sf
    except ImportError:
        return
    try:
        import torchcodec  # noqa: F401
        has_torchcodec = True
    except ImportError:
        has_torchcodec = False

    if not has_torchcodec and not getattr(torchaudio.load, "__axory_shim__", False):
        def _load(uri, frame_offset=0, num_frames=-1, normalize=True,
                  channels_first=True, **_ignored):
            with sf.SoundFile(uri) as handle:
                rate = handle.samplerate
                if frame_offset:
                    handle.seek(frame_offset)
                frames = -1 if num_frames in (-1, None) else num_frames
                data = handle.read(
                    frames=frames,
                    dtype="float32" if normalize else "int32",
                    always_2d=True,
                )
            tensor = torch.from_numpy(data)
            return (tensor.T.contiguous() if channels_first else tensor), rate

        _load.__axory_shim__ = True
        torchaudio.load = _load

    if not getattr(torchaudio.save, "__axory_shim__", False):
        def _save(uri, src, sample_rate, channels_first=True, format=None,
                  **_ignored):
            data = src.detach().to("cpu")
            if data.dim() == 1:
                data = data.unsqueeze(0 if channels_first else 1)
            samples = data.T if channels_first else data
            if samples.dtype in (torch.int16, torch.int32):
                # PCM in, PCM out. soundfile writes these bit-exact, and the
                # `.to(torch.float32)` this branch replaces did not: it handed
                # `sf.write` amplitudes of ±32767 against a full scale of 1.0,
                # so every sample clipped and the file came out as full-scale
                # noise. DeepFilterNet's `save_audio` casts to int16 by
                # default, which is how it was found.
                array = samples.numpy()
            elif not samples.dtype.is_floating_point:
                limits = torch.iinfo(samples.dtype)
                scale = float(max(abs(limits.min), limits.max))
                array = (samples.to(torch.float32) / scale).numpy()
            else:
                array = samples.to(torch.float32).numpy()
            # torchaudio infers the container from `format` when the target is
            # a file object; soundfile refuses to guess and raises "No format
            # specified and unable to get format from file extension". Callers
            # that write to a `BytesIO` — Step-Audio's tokenizer hands one to
            # its ASR encoder for every reference clip — always pass it.
            sf.write(uri, array, int(sample_rate),
                     format=str(format).upper() if format else None)

        _save.__axory_shim__ = True
        if has_torchcodec:
            native_save = torchaudio.save

            def _save_via_path_or_soundfile(uri, src, *args, **kwargs):
                if isinstance(uri, (str, os.PathLike)):
                    return native_save(uri, src, *args, **kwargs)
                return _save(uri, src, *args, **kwargs)

            _save_via_path_or_soundfile.__axory_shim__ = True
            torchaudio.save = _save_via_path_or_soundfile
        else:
            torchaudio.save = _save


def _reply(payload: dict) -> None:
    """Write one protocol response to the parent and flush it."""
    _CHANNEL.write(json.dumps(payload) + "\n")
    _CHANNEL.flush()


def _as_rate(value: object) -> object:
    """Coerce one recipe-returned sample rate to an int, or None."""
    try:
        rate = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return rate or None


def _normalise_rates(returned: object, count: int) -> list:
    """Spread whatever `synthesize_batch` returned over `count` outputs.

    Recipes are allowed to return a list of per-clip rates, a single rate for
    the whole batch (the common case — one model, one output rate), or nothing
    at all. The parent reads the WAV either way, so `None` is a legitimate
    answer; being lenient here keeps that leniency out of every recipe.
    """
    if isinstance(returned, (list, tuple)):
        rates = [_as_rate(item) for item in returned][:count]
        return rates + [None] * (count - len(rates))
    return [_as_rate(returned)] * count


def main() -> int:
    """Load the recipe, then serve load/synth/exit until stdin closes.

    Failures are reported as `{"ok": false, ...}` rather than raised, so the
    parent gets the message and traceback while this process stays alive for
    the next request.
    """
    if len(sys.argv) < 4:
        _reply({"ok": False, "error": "usage: worker <recipe.py> <model_id> <device>"})
        return 2
    recipe_path, hf_model_id, device = sys.argv[1], sys.argv[2], sys.argv[3]

    try:
        ns = runpy.run_path(recipe_path)
    except BaseException as exc:
        _reply({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-3000:],
        })
        return 1

    runtime = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            _reply({"ok": False, "error": f"bad request: {exc}"})
            continue

        cmd = req.get("cmd")
        try:
            if cmd == "load":
                _disable_broken_cpu_convolution()
                _restore_torchaudio_decoders()
                runtime = ns["load"](hf_model_id, device)
                _reply({
                    "ok": True,
                    "batch": callable(ns.get("synthesize_batch")),
                    # 0 means "the recipe did not say"; the parent picks.
                    "max_batch": int(ns.get("MAX_BATCH") or 0),
                })
            elif cmd == "synth_batch":
                if runtime is None:
                    raise RuntimeError("synth_batch before load")
                batch_fn = ns.get("synthesize_batch")
                if not callable(batch_fn):
                    raise RuntimeError("recipe defines no synthesize_batch")
                items = req.get("items") or []
                rates = batch_fn(
                    runtime,
                    [item["text"] for item in items],
                    [item["out_wav"] for item in items],
                    voice_ids=[item.get("voice_id") or "default" for item in items],
                    languages=[item.get("language") or "Auto" for item in items],
                )
                _reply({"ok": True, "sample_rates": _normalise_rates(rates, len(items))})
            elif cmd == "synth":
                if runtime is None:
                    raise RuntimeError("synth before load")
                sr = ns["synthesize"](
                    runtime,
                    req["text"],
                    req["out_wav"],
                    voice_id=req.get("voice_id") or "default",
                    language=req.get("language") or "Auto",
                )
                _reply({"ok": True, "sample_rate": int(sr) if sr else None})
            elif cmd == "exit":
                _reply({"ok": True})
                return 0
            else:
                _reply({"ok": False, "error": f"unknown cmd {cmd!r}"})
        except BaseException as exc:
            _reply({
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-3000:],
            })
    return 0


if __name__ == "__main__":
    sys.exit(main())
