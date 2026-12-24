"""The example launchers: a job that dies is restarted and ends up the same."""

import os
import pathlib
import signal
import subprocess
import sys
import time

import numpy as np

from examples.launch import local
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import run
from jaxlit.testing import toy

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = pathlib.Path(__file__).with_name("runpod.sh")

# A project's `__main__`, whose process 1 dies without warning at step 10 of its
# first attempt. Checkpoints are at 5, 10 and so on.
PROGRAM = """
import enum, os, pathlib, signal, sys
import attrs, jax, numpy as np
import jaxlit as jl
from jaxlit.testing import toy

HERE = pathlib.Path(__file__).parent

class Preset(enum.Enum):
    TOY = attrs.evolve(
        toy.resume_config(20, jl.ParallelismConfig()),
        triggers=jl.Triggers(log=None, eval=None, checkpoint=jl.Every(n=5)),
    )

@attrs.frozen(kw_only=True)
class DieOnce(jl.Callback):
    trigger: jl.Trigger = jl.Every(n=1)

    def begin(self, state):
        with (HERE / f"starts_{jax.process_index()}").open("a") as f:
            f.write(f"{int(state.step)} ")

    def fire(self, cb, event):
        mark = HERE / "died"
        if event.step == 10 and jax.process_index() == 1 and not mark.exists():
            mark.touch()
            os.kill(os.getpid(), signal.SIGKILL)
        return None, jl.Control.CONTINUE

    def end(self, cb, state):
        if jax.process_index() == 0:
            np.savez(HERE / "out.npz", *toy.flat_params(state))

jl.cli.main(Preset, callbacks=lambda ctx: (DieOnce(),))
"""


def test_a_killed_process_costs_nothing_but_time(tmp_path: pathlib.Path) -> None:
    """Killed at step 10 and restarted, two processes match one that never stopped.

    Args:
      tmp_path: the program, its workdir and its output.
    """
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    workdir = tmp_path / "run"
    command = [
        *(sys.executable, "-m", "examples.launch.local"),
        *("--processes=2", "--cpu_devices=2", "--max_restarts=1", "--"),
        *(sys.executable, str(program), f"--workdir={workdir}"),
    ]
    done = subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr[-4000:]
    assert "restart 1/1" in done.stdout
    # The second attempt went on from a checkpoint, not from the beginning.
    first, second = (tmp_path / "starts_0").read_text().split()
    assert first == "0"
    assert int(second) in (5, 10)

    reference = run(
        toy.resume_config(20, ParallelismConfig()), workdir=tmp_path / "reference"
    )
    with np.load(tmp_path / "out.npz") as npz:
        got = [npz[f"arr_{i}"] for i in range(len(npz.files))]
    for a, b in zip(got, toy.flat_params(reference), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_local_gives_up_after_max_restarts() -> None:
    """A command that always fails is tried `1 + max_restarts` times."""
    fails = [sys.executable, "-c", "import sys; sys.exit(7)"]
    previous = signal.getsignal(signal.SIGTERM)
    try:
        args = ["--processes=1", "--max_restarts=1", "--cpu_devices=1", "--"]
        assert local.main([*args, *fails]) == 7
    finally:
        signal.signal(signal.SIGTERM, previous)


def runpod(
    tmp_path: pathlib.Path, body: str, **env: str
) -> subprocess.CompletedProcess[str]:
    """Run `runpod.sh` on a small shell command.

    Args:
      tmp_path: the working directory.
      body: the command, as bash; the launch flags are its arguments.
      **env: extra environment variables.

    Returns:
      The finished process.
    """
    return subprocess.run(
        ["bash", str(SCRIPT), "bash", "-c", body, "command"],
        cwd=tmp_path,
        env={**os.environ, "RESTART_DELAY": "0", **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_runpod_flags_come_from_the_cluster(tmp_path: pathlib.Path) -> None:
    """A cluster's variables become the launch flags; one pod gets none.

    Args:
      tmp_path: the working directory.
    """
    body = 'echo "$@ $NCCL_SOCKET_IFNAME"'
    cluster = {
        "PRIMARY_ADDR": "10.0.0.1",
        "PRIMARY_PORT": "29400",
        "NUM_NODES": "2",
        "NODE_RANK": "1",
        "WORLD_SIZE": "16",
    }
    assert runpod(tmp_path, body, **cluster).stdout.split() == [
        "--coordinator=10.0.0.1:29400",
        "--num_processes=2",
        "--process_id=1",
        "ens1",
    ]
    assert runpod(tmp_path, body).stdout.split() == []


def test_runpod_restarts_until_success(tmp_path: pathlib.Path) -> None:
    """A failure is retried; success ends it; the last code is passed on.

    Args:
      tmp_path: the working directory.
    """
    done = runpod(tmp_path, "echo try; [[ -e ok ]] || { touch ok; exit 3; }")
    assert (done.returncode, done.stdout.count("try")) == (0, 2)
    done = runpod(tmp_path, "echo try; exit 3", MAX_RESTARTS="1")
    assert (done.returncode, done.stdout.count("try")) == (3, 2)


def test_runpod_passes_a_stop_request_on(tmp_path: pathlib.Path) -> None:
    """SIGTERM reaches the command, which gets to finish, and is not restarted.

    Args:
      tmp_path: the working directory.
    """
    body = (
        "trap 'sleep 0.5; echo saved >> log; exit 143' TERM; echo up >> log; "
        "while true; do sleep 0.1; done"
    )
    log = tmp_path / "log"
    proc = subprocess.Popen(["bash", str(SCRIPT), "bash", "-c", body], cwd=tmp_path)
    deadline = time.monotonic() + 30
    while not log.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 143
    assert log.read_text().split() == ["up", "saved"]
