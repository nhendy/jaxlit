"""`run`: an experiment from config to trained state, with the usual wiring.

`jaxlit.loop.fit` is the bare loop; `run` is what an entry point calls. From an
`ExperimentConfig` and a workdir it builds the writers, the device mesh and
the checkpoint manager, restores the latest checkpoint if there is one, adds
the standard callbacks the config's `Triggers` ask for, and calls `fit`:

    state = jl.run(Preset.TINY.value, workdir=pathlib.Path("runs/a"))

Run it again with the same workdir and it continues from the latest checkpoint
with the next batch, so a launcher makes a run fault tolerant by restarting the
command until it exits with 0 (`examples/launch`).

`jaxlit.cli.main` builds the config from the command line and calls this.
"""

import itertools
import pathlib
import signal
from collections.abc import Callable, Sequence
from typing import Any

import attrs
import jax
import orbax.checkpoint as ocp

from jaxlit.callbacks import (
    Callback,
    Checkpoint,
    Evaluate,
    LogMetrics,
    StopOnSignal,
    restore_latest,
)
from jaxlit.config import ExperimentConfig
from jaxlit.data import Data
from jaxlit.distributed import Partitioner, Shard, host_any, require_shared
from jaxlit.export import run_writer
from jaxlit.loop import fit
from jaxlit.metrics import Metrics
from jaxlit.state import Stepped
from jaxlit.task import Task
from jaxlit.tracking import Wandb
from jaxlit.writers import MetricWriter

# Under the workdir.
CHECKPOINT_DIR = "ckpt"


class Interrupted(SystemExit):
    """The run was told to exit (SIGTERM) and saved its state first.

    Left uncaught, the process exits with 143, as if the signal had killed it:
    a launcher sees an unfinished run, not a finished one.
    """

    def __init__(self, step: int) -> None:
        """Stopped at `step`.

        Args:
          step: batches used so far.
        """
        super().__init__(128 + signal.SIGTERM)
        self.step = step


@attrs.frozen(kw_only=True)
class RunContext[StateT: Stepped, BatchT, MetricsT, EvalMetricsT]:
    """What `run` built, for the callbacks a caller adds to it."""

    # The experiment being run.
    config: ExperimentConfig[Task[StateT, BatchT, MetricsT, EvalMetricsT], Data[BatchT]]
    # Logs, checkpoints and `config.yaml` go here.
    workdir: pathlib.Path
    # The device mesh `fit` trains on; give it to any callback that computes.
    partitioner: Partitioner
    # Every writer of the run: stdout, CSV, and TensorBoard and W&B when on.
    writer: MetricWriter
    # Orbax manager of `<workdir>/ckpt`.
    manager: ocp.CheckpointManager
    # The W&B run being logged to, for callbacks that upload media or files;
    # None without W&B.
    wandb: Wandb | None


type CallbackFactory[StateT: Stepped, BatchT, MetricsT, EvalMetricsT] = Callable[
    [RunContext[StateT, BatchT, MetricsT, EvalMetricsT]],
    Sequence[Callback[StateT, MetricsT, Any]],
]


def run[StateT: Stepped, BatchT, MetricsT: Metrics, EvalMetricsT: Metrics](
    config: ExperimentConfig[
        Task[StateT, BatchT, MetricsT, EvalMetricsT], Data[BatchT]
    ],
    *,
    workdir: pathlib.Path | str,
    callbacks: CallbackFactory[StateT, BatchT, MetricsT, EvalMetricsT] | None = None,
    wandb: Wandb | None = None,
) -> StateT:
    """Train `config.task` on `config.data` in `workdir`, resuming from its latest checkpoint.

    In order: check that all processes share `workdir`; write `config.yaml` and
    open the writers; read `config.data`'s eval batches for this process, and its
    train batches from the first one the latest checkpoint has not used; build the mesh of `config.parallelism`;
    restore the latest checkpoint (sharded as `config.parallelism` says,
    however it was sharded when saved) or start fresh; add `LogMetrics`, one `Evaluate` per eval set
    and `Checkpoint` as `config.triggers` say, then `callbacks(ctx)`; call
    `fit` with `config.hooks`.

    Multi-host: every process calls `run` with the same arguments, after
    `jaxlit.distributed.initialize`. Each reads its own shard of the data.

    A SIGTERM to any process saves the state and stops them all.

    Args:
      config: the task, its data, and how to run them.
      workdir: logs, checkpoints and `config.yaml`; created if missing.
      callbacks: builds extra callbacks from what `run` built (`RunContext`),
        so they can share its writer and mesh. Run after the standard ones.
      wandb: also log to this W&B run; None for no W&B.

    Returns:
      The final state.

    Raises:
      Interrupted: on every process, if a SIGTERM stopped the run.
      RuntimeError: if the processes do not share `workdir`.
    """
    stopper = StopOnSignal[StateT, MetricsT]()
    with stopper.listening():
        final = _train(
            config,
            workdir=pathlib.Path(workdir).absolute(),
            callbacks=callbacks,
            wandb=wandb,
            stopper=stopper,
        )
        if host_any(stopper.received.is_set()):
            raise Interrupted(int(final.step))
    return final


def _train[StateT: Stepped, BatchT, MetricsT: Metrics, EvalMetricsT: Metrics](
    config: ExperimentConfig[
        Task[StateT, BatchT, MetricsT, EvalMetricsT], Data[BatchT]
    ],
    *,
    workdir: pathlib.Path,
    callbacks: CallbackFactory[StateT, BatchT, MetricsT, EvalMetricsT] | None,
    wandb: Wandb | None,
    stopper: StopOnSignal[StateT, MetricsT],
) -> StateT:
    """`run`'s body, with a signal already being listened for.

    Args:
      config: the task, its data, and how to run them.
      workdir: the run's absolute workdir.
      callbacks: builds extra callbacks.
      wandb: the W&B run to log to, or None.
      stopper: stops the loop on a signal.

    Returns:
      The final state, saved if checkpoints are on.
    """
    require_shared(workdir)
    task = config.task
    loop = config.loop
    writer = run_writer(config, workdir, wandb=wandb)
    shard = Shard.current()
    manager = ocp.CheckpointManager(
        workdir / CHECKPOINT_DIR,
        options=ocp.CheckpointManagerOptions(
            max_to_keep=config.triggers.keep_checkpoints
        ),
    )
    # A checkpoint's number is the batches used up to it.
    start = manager.latest_step() or 0
    batches = iter(config.data.train(seed=loop.seed, shard=shard, start=start))
    evals = config.data.eval(shard=shard)

    partitioner = Partitioner.create(config.parallelism.mesh)
    sharding = config.parallelism.sharding
    first = next(batches, None)
    if first is None:  # finite data, all used: any batch shows the shapes
        example = next(
            iter(config.data.train(seed=loop.seed, shard=shard, start=0)), None
        )
        if example is None:
            raise ValueError("the data has no training batches")
    else:
        example = first
        batches = itertools.chain([first], batches)
    abstract = partitioner.abstract_state(
        task.init, jax.random.key(loop.seed), partitioner.to_global(example), sharding
    )
    state = restore_latest(manager, abstract)

    triggers = config.triggers
    standard: list[Callback[StateT, MetricsT, Any]] = [stopper]
    # Before the evals: a machine being taken back may not wait for one.
    if triggers.checkpoint is not None:
        standard.append(Checkpoint(trigger=triggers.checkpoint, manager=manager))
    if triggers.log is not None:
        standard.append(
            LogMetrics(
                trigger=triggers.log,
                writer=writer,
                learning_rate=task.learning_rate,
            )
        )
    if triggers.eval is not None:
        standard.extend(
            Evaluate(
                trigger=triggers.eval,
                task=task,
                batches=eval_set,
                writer=writer,
                partitioner=partitioner,
                name=name,
            )
            for name, eval_set in evals.items()
        )
    ctx = RunContext(
        config=config,
        workdir=workdir,
        partitioner=partitioner,
        writer=writer,
        manager=manager,
        wandb=wandb,
    )
    extra = () if callbacks is None else callbacks(ctx)

    final = fit(
        task,
        config=loop,
        train=batches,
        hooks=config.hooks,
        callbacks=(*standard, *extra),
        state=state,
        start=start,
        partitioner=partitioner,
        sharding=sharding,
    )
    writer.flush()
    manager.wait_until_finished()
    return final
