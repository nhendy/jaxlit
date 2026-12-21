"""`run`: the standard wiring around `fit`, on the toy task."""

import csv
import pathlib
from collections.abc import Iterable, Mapping

import attrs
import pytest

from jaxlit.callbacks import AtEnd, Callback, Control, Every, StepEvent
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.distributed import Shard
from jaxlit.run import RunContext, run
from jaxlit.task import Task
from jaxlit.testing import toy


@attrs.frozen(kw_only=True)
class DataToy(toy.ToyTask):
    """The toy task, with its data on the task as `run` needs."""

    def train_data(self, *, seed: int, shard: Shard) -> Iterable[toy.ToyBatch]:
        """This process's rows of the toy batches.

        Args:
          seed: unused; the toy batches are fixed.
          shard: which rows this process reads.

        Returns:
          Endless batches.
        """
        return (
            toy.local_slice(b, shard.index, shard.count) for b in toy.global_batches()
        )

    def eval_data(self, *, shard: Shard) -> Mapping[str, Iterable[toy.ToyBatch]]:
        """Two named eval sets, so each is logged under its own name.

        Args:
          shard: unused; one process.

        Returns:
          `val` and `test`.
        """
        batches = toy.eval_batches(toy.eval_set(), 8)
        return {"val": batches, "test": batches[:2]}


def config(num_steps: int) -> ExperimentConfig[DataToy]:
    """The toy task, logging every 5 steps and checkpointing at the end.

    Args:
      num_steps: train steps.

    Returns:
      The config.
    """
    return ExperimentConfig(
        task=DataToy(),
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


def test_a_task_without_train_data_says_so(tmp_path: pathlib.Path) -> None:
    """`run` on a task that only `fit` could drive names what is missing.

    Args:
      tmp_path: the workdir.
    """
    task: Task = toy.ToyTask()
    with pytest.raises(NotImplementedError, match="train_data"):
        run(ExperimentConfig(task=task, loop=LoopConfig(num_steps=5)), workdir=tmp_path)
