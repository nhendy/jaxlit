"""Run a training command as several processes on this machine, restarting it if it dies.

    # one process per GPU, on a machine with 4
    python -m examples.launch.local --processes=4 -- \\
        python -m examples.mnist.main --workdir=runs/a

    # no GPU: two processes with two pretend CPU devices each
    python -m examples.launch.local --processes=2 --cpu_devices=2 -- \\
        python -m examples.mnist.main --preset=tiny --workdir=runs/a

An example to copy, not part of jaxlit: it imports nothing from it. All a
launcher owes a training command is three flags (`--coordinator`,
`--num_processes`, `--process_id`), and a rerun when it fails. The command
resumes from its last checkpoint, because its `--workdir` has not changed.

You do not need this for one machine: a single process drives all of its GPUs.
One process per GPU can be faster; measure both.
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Sequence

import attrs

# How long the other processes get to exit once one has failed.
GRACE_SECONDS = 10.0


def free_port() -> int:
    """A localhost TCP port that was free a moment ago.

    Returns:
      The port number.
    """
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@attrs.frozen(kw_only=True)
class Job:
    """One training command, run as several processes that form one JAX job."""

    # The training command, without the three launch flags.
    command: tuple[str, ...]
    # Processes to start.
    processes: int = attrs.field(validator=attrs.validators.gt(0))
    # Pretend CPU devices per process; None gives each process one GPU.
    cpu_devices: int | None = None

    def _start(self, index: int, port: int) -> subprocess.Popen[bytes]:
        """Start one process of the job.

        Args:
          index: its process id.
          port: the coordinator's port, the same for all of them.

        Returns:
          The running process.
        """
        flags = [
            f"--coordinator=localhost:{port}",
            f"--num_processes={self.processes}",
            f"--process_id={index}",
        ]
        env = dict(os.environ)
        if self.cpu_devices is None:
            env["CUDA_VISIBLE_DEVICES"] = str(index)
        else:
            flags.append("--cpu_collectives=gloo")
            env["JAX_PLATFORMS"] = "cpu"
            env["XLA_FLAGS"] = (
                f"--xla_force_host_platform_device_count={self.cpu_devices}"
            )
        return subprocess.Popen([*self.command, *flags], env=env)

    def run(self) -> int:
        """Run the job once, to the end or to the first failure.

        A SIGTERM or Ctrl-C here is passed on, so that the run saves its state.

        Returns:
          0 if every process succeeded, else the first failure's exit code.
        """
        port = free_port()
        procs = [self._start(i, port) for i in range(self.processes)]
        try:
            while any(p.poll() is None for p in procs):
                if any(p.poll() for p in procs):
                    break
                time.sleep(0.2)
            return next((p.returncode for p in procs if p.poll()), 0)
        except (KeyboardInterrupt, SystemExit):
            for p in procs:
                p.send_signal(signal.SIGTERM)
            raise
        finally:
            self._stop(procs)

    def _stop(self, procs: Sequence[subprocess.Popen[bytes]]) -> None:
        """Wait briefly for every process to exit, then kill what is left.

        The rest of a job cannot go on without a process that died.

        Args:
          procs: the job's processes.
        """
        deadline = time.monotonic() + GRACE_SECONDS
        for p in procs:
            try:
                p.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command after `--`, restarting it when it fails.

    Args:
      argv: the arguments; None for `sys.argv[1:]`.

    Returns:
      The last attempt's exit code.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--processes", type=int, required=True)
    parser.add_argument("--cpu_devices", type=int, default=None)
    parser.add_argument("--max_restarts", type=int, default=3)
    parser.add_argument("command", nargs="+", help="the training command, after --")
    args = parser.parse_args(argv)

    # So a SIGTERM reaches `Job.run` the way Ctrl-C does.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    job = Job(
        command=tuple(args.command),
        processes=args.processes,
        cpu_devices=args.cpu_devices,
    )
    code = job.run()
    for attempt in range(1, args.max_restarts + 1):
        if code == 0:
            break
        print(f"exit code {code}; restart {attempt}/{args.max_restarts}", flush=True)
        code = job.run()
    return code


if __name__ == "__main__":
    sys.exit(main())
