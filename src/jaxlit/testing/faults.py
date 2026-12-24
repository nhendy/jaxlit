"""Worker: a fake multi-host job that is interrupted, resumed and misconfigured.

    python -m jaxlit.testing.faults <process_id> <num_processes> <port> \\
        <workdir> <out.npz>

Takes the arguments of `jaxlit.testing.multiprocess`, whose `launch` starts it.
"""

import os
import pathlib
import signal
import sys

import attrs
import jax
import numpy as np

from jaxlit.callbacks import Callback, Control, Every, StepEvent
from jaxlit.distributed import (
    Coordinator,
    CpuCollectives,
    initialize,
    primary_first,
    require_shared,
)
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import Interrupted, RunContext, run
from jaxlit.testing import toy

SIGNAL_AT = 10
NUM_STEPS = 20


@attrs.frozen(kw_only=True)
class SignalOneProcess(Callback[toy.ToyState, toy.ToyMetrics, None]):
    """Sends SIGTERM to process 1 only, as when one machine is taken back."""

    def begin(self, state: toy.ToyState) -> None:
        """No state to keep.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          None.
        """
        return

    def fire(
        self, cb: None, event: StepEvent[toy.ToyState, toy.ToyMetrics]
    ) -> tuple[None, Control]:
        """Signal this process, if it is process 1 and `SIGNAL_AT` is reached.

        Args:
          cb: unused; always None.
          event: supplies the step.

        Returns:
          `(None, CONTINUE)`: only the signal asks to stop.
        """
        if jax.process_index() == 1 and event.step == SIGNAL_AT:
            os.kill(os.getpid(), signal.SIGTERM)
        return None, Control.CONTINUE


def signalled(
    ctx: RunContext[toy.ToyState, toy.ToyBatch, toy.ToyMetrics, toy.ToyMetrics],
) -> tuple[SignalOneProcess]:
    """The `callbacks` argument of the interrupted run.

    Args:
      ctx: what `run` built; unused.

    Returns:
      The callback.
    """
    del ctx
    return (SignalOneProcess(trigger=Every(n=1)),)


def unshared_error(directory: pathlib.Path) -> str:
    """What `require_shared` says about a directory.

    Args:
      directory: a different directory on every process.

    Returns:
      The error's text; empty if there was none.
    """
    try:
        require_shared(directory, timeout=1)
    except RuntimeError as error:
        return str(error)
    return ""


def main(
    process_id: int, num_processes: int, port: int, workdir: str, out: str
) -> None:
    """Join the job, go through each fault, and report.

    Saves to `out`, in order: the error for separate disks, whether process 0's
    file was there when `primary_first` let this process in, the exit code and
    step of the interrupted run, the resumed run's final step, and its params.

    Args:
      process_id: this process's index.
      num_processes: processes in the job.
      port: the coordinator's port on localhost.
      workdir: shared workdir.
      out: path of this process's `.npz`.
    """
    initialize(
        Coordinator(
            address=f"localhost:{port}",
            num_processes=num_processes,
            process_id=process_id,
            cpu_collectives=CpuCollectives.GLOO,
        )
    )
    work = pathlib.Path(workdir)
    error = unshared_error(work / f"disk_{process_id}")

    downloaded = work / "downloaded"
    with primary_first():
        found = downloaded.exists()
        downloaded.touch()

    config = toy.resume_config(NUM_STEPS, ParallelismConfig())
    code, step = 0, 0
    try:
        run(config, workdir=work / "run", callbacks=signalled)
    except Interrupted as stop:
        code, step = int(str(stop.code)), stop.step
    state = run(config, workdir=work / "run")
    np.savez(
        out,
        np.asarray(error),
        np.asarray(found),
        np.asarray(code),
        np.asarray(step),
        np.asarray(int(state.step)),
        *toy.flat_params(state),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
