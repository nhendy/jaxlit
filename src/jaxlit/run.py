"""`run`: an experiment from config to trained state, with the usual wiring.

`jaxlit.loop.fit` is the bare loop; `run` is what an entry point calls. From an
`ExperimentConfig` and a workdir it builds the writers, the device mesh and
the checkpoint manager, restores the latest checkpoint if there is one, adds
the standard callbacks the config's `Triggers` ask for, and calls `fit`:

    state = jl.run(Preset.TINY.value, workdir=pathlib.Path("runs/a"))

`jaxlit.cli.main` builds the config from the command line and calls this.
"""

import itertools
import pathlib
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
    restore_latest,
)
from jaxlit.config import ExperimentConfig
from jaxlit.data import Data
from jaxlit.distributed import Partitioner, Shard
from jaxlit.export import run_writer
from jaxlit.loop import fit
from jaxlit.metrics import Metrics
from jaxlit.state import Stepped
from jaxlit.task import Task
from jaxlit.tracking import Wandb
from jaxlit.writers import MetricWriter

# Under the workdir.
CHECKPOINT_DIR = "ckpt"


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

    In order: write `config.yaml` and open the writers; read `config.data`'s train
    and eval batches for this process; build the mesh of `config.parallelism`;
    restore the latest checkpoint (sharded as `config.parallelism` says,
    however it was sharded when saved) or start fresh; add `LogMetrics`, one `Evaluate` per eval set
    and `Checkpoint` as `config.triggers` say, then `callbacks(ctx)`; call
    `fit` with `config.hooks`.

    Multi-host: every process calls `run` with the same arguments, after
    `jaxlit.distributed.initialize`. Each reads its own shard of the data.

    Args:
      config: the task, its data, and how to run them.
      workdir: logs, checkpoints and `config.yaml`; created if missing.
      callbacks: builds extra callbacks from what `run` built (`RunContext`),
        so they can share its writer and mesh. Run after the standard ones.
      wandb: also log to this W&B run; None for no W&B.

    Returns:
      The final state.
    """
    workdir = pathlib.Path(workdir).absolute()
    task = config.task
    loop = config.loop
    writer = run_writer(config, workdir, wandb=wandb)
    shard = Shard.current()
    batches = iter(config.data.train(seed=loop.seed, shard=shard))
    evals = config.data.eval(shard=shard)

    partitioner = Partitioner.create(config.parallelism.mesh)
    sharding = config.parallelism.sharding
    manager = ocp.CheckpointManager(workdir / CHECKPOINT_DIR)
    first = next(batches)
    abstract = partitioner.abstract_state(
        task.init, jax.random.key(loop.seed), partitioner.to_global(first), sharding
    )
    state = restore_latest(manager, abstract)

    triggers = config.triggers
    standard: list[Callback[StateT, MetricsT, Any]] = []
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
    if triggers.checkpoint is not None:
        standard.append(Checkpoint(trigger=triggers.checkpoint, manager=manager))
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
        train=itertools.chain([first], batches),
        hooks=config.hooks,
        callbacks=(*standard, *extra),
        state=state,
        partitioner=partitioner,
        sharding=sharding,
    )
    writer.flush()
    manager.wait_until_finished()
    return final
