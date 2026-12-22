"""`run`: the standard wiring around `fit`, on the toy task."""

import csv
import dataclasses
import pathlib

import attrs
import jax
import jax.numpy as jnp
import numpy as np

from jaxlit.callbacks import AtEnd, Callback, Control, Every, StepEvent
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.distributed import MeshConfig, Shard
from jaxlit.hooks import StepHook
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import RunContext, run
from jaxlit.testing import toy


def config(num_steps: int) -> ExperimentConfig[toy.ToyTask, toy.ToyData]:
    """The toy task, logging every 5 steps and checkpointing at the end.

    Args:
      num_steps: train steps.

    Returns:
      The config.
    """
    return ExperimentConfig(
        task=toy.ToyTask(),
        data=toy.ToyData(),
        loop=LoopConfig(num_steps=num_steps, steps_per_call=5),
        triggers=Triggers(log=Every(n=5), eval=Every(n=10), checkpoint=AtEnd()),
    )


def rows(workdir: pathlib.Path) -> list[dict[str, str]]:
    """The run's metrics.csv.

    Args:
      workdir: the run's workdir.

    Returns:
      One dict per row.
    """
    with (workdir / "metrics.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_trains_logs_each_eval_set_and_resumes(tmp_path: pathlib.Path) -> None:
    """A run writes its config, logs, evaluates every set, and a rerun resumes.

    Args:
      tmp_path: the workdir.
    """
    state = run(config(10), workdir=tmp_path)
    assert int(state.step) == 10
    assert (tmp_path / "config.yaml").exists()
    first = rows(tmp_path)
    assert {"train/loss", "eval/val/loss", "eval/test/loss"} <= set(first[0])
    assert [r["step"] for r in first if r["eval/val/loss"]] == ["10"]

    # A bigger budget in the same workdir continues from step 10, not 0.
    resumed = run(config(20), workdir=tmp_path)
    assert int(resumed.step) == 20
    steps = [int(r["step"]) for r in rows(tmp_path) if r["train/loss"]]
    assert steps == [5, 10, 15, 20]


def test_extra_callbacks_share_what_run_built(tmp_path: pathlib.Path) -> None:
    """`callbacks` gets the run's writer and workdir, and runs every iteration.

    Args:
      tmp_path: the workdir.
    """

    @attrs.frozen(kw_only=True)
    class Marker(Callback[toy.ToyState, toy.ToyMetrics, None]):
        """Writes `marker` on every firing."""

        ctx: RunContext[toy.ToyState, toy.ToyBatch, toy.ToyMetrics, toy.ToyMetrics]

        def begin(self, state: toy.ToyState) -> None:
            """Nothing to keep.

            Args:
              state: unused.
            """

        def fire(
            self, cb: None, event: StepEvent[toy.ToyState, toy.ToyMetrics]
        ) -> tuple[None, Control]:
            """Write the marker.

            Args:
              cb: unused.
              event: supplies the step.

            Returns:
              `(None, CONTINUE)`.
            """
            self.ctx.writer.write_scalars(event.step, [("marker", 1.0)])
            return None, Control.CONTINUE

    cfg = attrs.evolve(
        config(10), triggers=Triggers(log=None, eval=None, checkpoint=None)
    )
    seen: list[pathlib.Path] = []

    def callbacks(
        ctx: RunContext[toy.ToyState, toy.ToyBatch, toy.ToyMetrics, toy.ToyMetrics],
    ) -> list[Marker]:
        """Record the workdir `run` passed, and add the marker.

        Args:
          ctx: what `run` built.

        Returns:
          The marker callback.
        """
        seen.append(ctx.workdir)
        return [Marker(trigger=Every(n=5), ctx=ctx)]

    run(cfg, workdir=tmp_path, callbacks=callbacks)
    assert seen == [tmp_path.absolute()]
    assert [r["step"] for r in rows(tmp_path)] == ["5", "10"]
    assert not (tmp_path / "ckpt").exists() or not any((tmp_path / "ckpt").iterdir())


def test_toy_data_splits_eval_rows_across_processes() -> None:
    """Each process's eval rows are its own, and together they are every row once."""
    rows_per_shard = [
        sum(len(b.y) for b in toy.ToyData().eval(shard=Shard(index=i, count=2))["val"])
        for i in range(2)
    ]
    assert sum(rows_per_shard) == toy.EVAL_EXAMPLES


@attrs.frozen(kw_only=True)
class ZeroParams(StepHook[toy.ToyState, toy.ToyMetrics]):
    """Sets every parameter to zero after each step; visible in the result."""

    def __call__(
        self, before: toy.ToyState, after: toy.ToyState, metrics: toy.ToyMetrics
    ) -> tuple[toy.ToyState, toy.ToyMetrics]:
        """Zero the params.

        Args:
          before: unused.
          after: the state after the step.
          metrics: passed through.

        Returns:
          `after` with zero params, and `metrics`.
        """
        del before
        zeros = jax.tree.map(jnp.zeros_like, after.params)
        return dataclasses.replace(after, params=zeros), metrics


def test_hooks_and_layout_come_from_the_config(tmp_path: pathlib.Path) -> None:
    """`run` compiles `config.hooks` into the step and builds `config.parallelism`'s mesh.

    Args:
      tmp_path: the workdir.
    """
    meshes: list[tuple[int, ...]] = []
    wandbs: list[object] = []

    def callbacks(
        ctx: RunContext[toy.ToyState, toy.ToyBatch, toy.ToyMetrics, toy.ToyMetrics],
    ) -> list[Callback[toy.ToyState, toy.ToyMetrics, None]]:
        """Record the mesh and W&B run `run` built.

        Args:
          ctx: what `run` built.

        Returns:
          No callbacks.
        """
        meshes.append(tuple(ctx.partitioner.mesh.devices.shape))
        wandbs.append(ctx.wandb)
        return []

    cfg = attrs.evolve(
        config(5),
        triggers=Triggers(log=None, eval=None, checkpoint=None),
        hooks=(ZeroParams(),),
        parallelism=ParallelismConfig(mesh=MeshConfig(data=1, fsdp=-1)),
    )
    state = run(cfg, workdir=tmp_path, callbacks=callbacks)
    assert all(not np.asarray(leaf).any() for leaf in jax.tree.leaves(state.params))
    assert meshes == [(1, len(jax.devices()), 1)]
    assert wandbs == [None]
