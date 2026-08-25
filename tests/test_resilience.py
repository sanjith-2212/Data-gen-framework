"""Does the fleet survive a model instance dying? Proven, not assumed.

A 3,400-hour run will hit every one of these: a clip the model refuses to speak,
a CUDA OOM that takes the process down, and a decoder that wedges forever on a
pathological input. Each has a different signature and a different correct
response, and the difference between handling them and not is the difference
between a run that finishes overnight and one that is found dead in the morning.

The failures are injected through the selftest backend rather than mocked, so
these exercise the real subprocess protocol, the real timeout, and the real
respawn. That costs a few seconds of wall clock, which is the right price.
"""
from __future__ import annotations

import builtins
import contextlib
import os
import signal
import sys
from pathlib import Path

import pytest

from axory.runners.base import SynthRequest
from axory.runners.pool import MAX_INSTANCE_RESTARTS, ModelPool
from axory.runners.selftest import spec as selftest_spec

pytestmark = pytest.mark.slow

_TEXT = "the quick brown fox jumps over the lazy dog near the river bank"


def _requests(count: int) -> list[SynthRequest]:
    return [
        SynthRequest(clip_id=f"c{i:03d}", text=f"{_TEXT} number {i}", language="en", seq=i)
        for i in range(count)
    ]


def _run(staging, count, *, instances=2, batch_size=1, **injected):
    spec = selftest_spec("resilience", str(staging), **injected)
    outcomes: list = []
    pool = ModelPool(
        spec, instances=instances, batch_size=batch_size, gpus=(0,),
        on_result=outcomes.append,
    )
    with pool:
        pool.submit_all(_requests(count))
    return pool, outcomes


def test_a_clip_the_model_refuses_does_not_kill_the_instance(staging):
    """Per-clip errors are data, not incidents: no restart, the rest still run."""
    # One instance, so the injected every-4th failure lands on a known count;
    # the counter lives in each worker process, not in the pool.
    pool, outcomes = _run(staging, 20, instances=1, fail_every=4)

    assert len(outcomes) == 20
    assert pool.stats.restarts == 0
    assert pool.stats.clips_failed == 5
    assert pool.stats.clips_ok == 15
    assert all(o.reason for o in outcomes if not o.ok)


def test_a_hard_crash_is_detected_and_the_instance_respawns(staging):
    """os._exit(9) mid-batch: the survivors must still be produced."""
    pool, outcomes = _run(staging, 16, instances=2, crash_after=3)

    assert len(outcomes) == 16, "every request must be accounted for, ok or not"
    assert pool.stats.restarts > 0
    assert pool.stats.clips_ok > 0


def test_a_wedged_instance_is_timed_out_rather_than_waited_on(staging, monkeypatch):
    """A process that stops answering is the failure mode with no error to catch."""
    monkeypatch.setattr("axory.runners.pool._SYNTH_TIMEOUT_SEC", 5.0)
    pool, outcomes = _run(staging, 12, instances=2, hang_after=2)

    assert len(outcomes) == 12
    assert pool.stats.restarts > 0
    assert any(not o.ok for o in outcomes)


def test_restarts_are_budgeted_so_a_broken_model_cannot_loop_forever(staging):
    """An instance that dies on every clip must be retired, not respawned forever.

    crash_after=1 means the fresh process dies on its second clip, again and
    again. Without a budget this is an infinite respawn loop that looks like
    progress in the logs and produces nothing.
    """
    pool, outcomes = _run(staging, 24, instances=1, crash_after=1)

    assert pool.stats.restarts <= MAX_INSTANCE_RESTARTS
    assert len(outcomes) == 24, "requests after the budget runs out still get outcomes"
    assert pool.healthy_instances == 0


def test_every_instance_pulls_from_the_shared_queue(staging):
    """Work-stealing, not round-robin: one slow instance must not stall the rest."""
    pool, outcomes = _run(staging, 40, instances=4)

    assert pool.stats.clips_ok == 40
    used = {o.instance for o in outcomes}
    assert len(used) == 4, f"only {used} did any work"


def test_a_model_that_cannot_load_at_all_fails_loudly(staging):
    """No instance came up: that is a model-level failure, and must propagate."""
    spec = selftest_spec("badload", str(staging), load_error="weights not found")
    with pytest.raises(Exception) as caught:
        ModelPool(spec, instances=1, gpus=(0,)).start()
    assert "weights not found" in str(caught.value)


def test_a_gated_repo_is_distinguishable_from_a_broken_one(staging):
    """Rule 14: gated models are deferred and retried, not written off."""
    spec = selftest_spec("gated", str(staging), load_error="gated")
    with pytest.raises(Exception) as caught:
        ModelPool(spec, instances=1, gpus=(0,)).start()
    assert "gated" in str(caught.value).lower()


def test_stats_report_throughput_in_audio_seconds_per_wall_second(staging):
    pool, _ = _run(staging, 8, instances=2)
    assert pool.stats.audio_seconds > 0
    assert pool.stats.realtime_factor > 0
    assert "RTF" in pool.stats.summary()


# ---------------------------------------------------------------------------
# The protocol channel
# ---------------------------------------------------------------------------


def test_a_model_that_prompts_cannot_eat_the_protocol():
    """`input()` in the worker would read a line of command JSON off stdin."""
    from axory.runners import worker

    assert builtins.input is worker._no_interactive_input
    trust = (
        "The repository X contains custom code which must be executed.\n"
        "Do you wish to run the custom code? [y/N] "
    )
    assert builtins.input(trust) == "y"
    with pytest.raises(EOFError):
        builtins.input("What is your name? ")


def test_the_isolated_env_host_guards_its_stdin_too():
    """The recipe host runs in a venv without axory, so it carries its own copy."""
    import tts_env_worker

    assert tts_env_worker._no_interactive_input("trust_remote_code? [y/N] ") == "y"
    with pytest.raises(EOFError):
        tts_env_worker._no_interactive_input("password: ")


# ---------------------------------------------------------------------------
# Child-process lifetime
# ---------------------------------------------------------------------------


def test_a_killed_parent_takes_its_installs_with_it(tmp_path):
    """An orphaned `pip install` once rewrote torch under a live run.

    The parent here exits the instant it has spawned two sleepers. Without
    PR_SET_PDEATHSIG the child outlives it — that is the whole failure — so the
    unguarded one is spawned alongside as a control, proving the test would
    catch a regression rather than passing because sleepers die anyway.
    """
    import subprocess
    import time

    import tts_env

    marker = tmp_path / "spawn.py"
    marker.write_text(
        "import subprocess, sys, tts_env\n"
        "for guard in (tts_env.die_with_parent, None):\n"
        "    tag = 'axorypdeathA' if guard else 'axorypdeathB'\n"
        "    subprocess.Popen(\n"
        "        [sys.executable, '-c', f'import time; time.sleep(30)  # {tag}'],\n"
        "        preexec_fn=guard,\n"
        "    )\n",
        encoding="utf-8",
    )
    # sys.path[0] is the script's own directory, so the repo has to be put on
    # the path explicitly for the child to find tts_env.
    subprocess.check_call(
        [sys.executable, str(marker)],
        env={**os.environ, "PYTHONPATH": str(Path(tts_env.__file__).parent)},
    )

    # pgrep -f takes an extended regex, so the tags are plain alphanumerics
    # rather than anything containing `sleep(30)`.
    def alive(tag: str) -> list[int]:
        out = subprocess.run(
            ["pgrep", "-f", tag], capture_output=True, text=True
        ).stdout.split()
        return [int(pid) for pid in out]

    deadline = time.time() + 10
    while alive("axorypdeathA") and time.time() < deadline:
        time.sleep(0.2)
    survivors, controls = alive("axorypdeathA"), alive("axorypdeathB")
    for pid in survivors + controls:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)

    assert controls, "control child died on its own; the test proves nothing"
    assert not survivors, "guarded child outlived its parent"


def test_cpu_convolution_does_not_take_the_worker_down():
    """oneDNN's conv kernels SIGFPE on this CPU; the worker must have it off.

    Run in a subprocess deliberately: the failure mode is a signal, not an
    exception, so an in-process check would kill the whole test session instead
    of reporting. A vocoder doing its last upsample on CPU is enough to hit it.
    """
    import subprocess

    script = (
        "from axory.runners.worker import disable_broken_cpu_convolution\n"
        "disable_broken_cpu_convolution()\n"
        "import torch\n"
        "assert not torch.backends.mkldnn.enabled\n"
        "torch.nn.Conv1d(256, 256, 3, padding=1)(torch.randn(1, 256, 200))\n"
        "print('survived')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert done.returncode == 0, f"rc={done.returncode} stderr={done.stderr[-500:]}"
    # Importing the worker rebinds sys.stdout to stderr — stdout is its
    # protocol channel — so the marker comes back on stderr.
    assert "survived" in done.stderr
