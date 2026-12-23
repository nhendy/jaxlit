"""`run`: the standard wiring around `fit`, on the toy task."""

import csv
import dataclasses
import pathlib
import signal
from collections.abc import Iterable, Mapping

import attrs
import grain
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.callbacks import AtEnd, Callback, Control, Every, StepEvent
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.distributed import MeshConfig, Shard
from jaxlit.hooks import StepHook
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import Interrupted, RunContext, run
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


# --- stopping and resuming ------------------------------------------------------


@attrs.frozen(kw_only=True)
class At(Callback[toy.ToyState, toy.ToyMetrics, None]):
    """At one step, stops the run or signals the process."""

    # The step to act on.
    step: int
    # Send this signal; None votes to stop instead.
    signum: signal.Signals | None = None
    trigger: Every = Every(n=1)

    def begin(self, state: toy.ToyState) -> None:
        """Nothing to keep.

        Args:
          state: unused.
        """

    def fire(
        self, cb: None, event: StepEvent[toy.ToyState, toy.ToyMetrics]
    ) -> tuple[None, Control]:
        """Act, if this is the step.

        Args:
          cb: unused.
          event: supplies the step.

        Returns:
          `(None, control)`: STOP at the step if there is no signal to send.
        """
        if event.step != self.step:
            return None, Control.CONTINUE
        if self.signum is None:
            return None, Control.STOP
        signal.raise_signal(self.signum)
        return None, Control.CONTINUE


def checkpoints(workdir: pathlib.Path) -> list[int]:
    """The steps saved in a workdir.

    Args:
      workdir: the run's workdir.

    Returns:
      The steps, in order.
    """
    return sorted(int(p.name) for p in (workdir / "ckpt").iterdir())


@pytest.mark.parametrize("trigger", [AtEnd(), Every(n=1000, and_at_end=True)])
def test_a_stopped_run_is_saved(tmp_path: pathlib.Path, trigger: AtEnd | Every) -> None:
    """A callback's STOP still runs what runs at the end: checkpoint and eval.

    Args:
      tmp_path: the workdir.
      trigger: when to checkpoint.
    """
    cfg = attrs.evolve(
        config(20), triggers=Triggers(log=None, eval=AtEnd(), checkpoint=trigger)
    )
    state = run(cfg, workdir=tmp_path, callbacks=lambda ctx: (At(step=10),))
    assert int(state.step) == 10
    assert checkpoints(tmp_path) == [10]
    assert [r["step"] for r in rows(tmp_path)] == ["10"]


@attrs.frozen(kw_only=True)
class NoisyTask(toy.ToyTask):
    """The toy task with fresh random noise on its inputs at every step."""

    def train_step(
        self, state: toy.ToyState, batch: toy.ToyBatch
    ) -> tuple[toy.ToyState, toy.ToyMetrics]:
        """A toy step on noisy inputs; the noise comes from the state's key.

        Args:
          state: the state before the step.
          batch: one global batch.

        Returns:
          `(state, metrics)`, as `ToyTask.train_step`.
        """
        state, key = state.next_rng()
        x = jnp.asarray(batch.x)
        noisy = x + 0.1 * jax.random.normal(key, x.shape)
        return super().train_step(state, toy.ToyBatch(x=noisy, y=batch.y))


@attrs.frozen(kw_only=True)
class ShuffledData:
    """64 fixed synthetic examples, reshuffled every epoch: 4 batches of 16."""

    def train(self, *, seed: int, shard: Shard, start: int) -> Iterable[toy.ToyBatch]:
        """Endless shuffled batches, through Grain.

        Args:
          seed: seeds the shuffle.
          shard: which rows this process reads.
          start: batches already trained on.

        Returns:
          The batches.
        """
        parts = [next(toy.global_batches(i)) for i in range(4)]
        examples = jax.tree.map(lambda *xs: np.concatenate(xs), *parts)
        ds = grain.MapDataset.range(64).shuffle(seed=seed).repeat()
        ds = ds[shard.index :: shard.count].batch(shard.local_size(16))[start:]
        return (jax.tree.map(lambda a, r=rows: a[r], examples) for rows in ds)

    def eval(self, *, shard: Shard) -> Mapping[str, Iterable[toy.ToyBatch]]:
        """No eval sets.

        Args:
          shard: unused.

        Returns:
          `{}`.
        """
        del shard
        return {}


def host_leaves(state: toy.ToyState) -> list[np.ndarray]:
    """Everything in a state: step, params, optimizer state and random key.

    Args:
      state: a training state.

    Returns:
      Each leaf as NumPy, in tree order.
    """
    plain = dataclasses.replace(state, rng=jax.random.key_data(state.rng))
    return [np.asarray(leaf) for leaf in jax.tree.leaves(plain)]


def test_stop_and_resume_equals_never_stopping(tmp_path: pathlib.Path) -> None:
    """Stopped by a SIGTERM and rerun, a run is bit for bit the one that never stopped.

    The whole final state and every logged loss must match. The stop falls in the
    middle of an epoch of shuffled data, and every step draws noise, so a
    repeated or skipped batch, or a key that is not restored, fails this.

    Args:
      tmp_path: holds both workdirs.
    """
    cfg = ExperimentConfig(
        task=NoisyTask(),
        data=ShuffledData(),
        loop=LoopConfig(num_steps=30, steps_per_call=5),
        triggers=Triggers(log=Every(n=5), eval=None),
    )
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(Interrupted) as stopped:
        run(
            cfg,
            workdir=tmp_path / "a",
            callbacks=lambda ctx: (At(step=10, signum=signal.SIGTERM),),
        )
    # The signal arrives after the vote at step 10, so the next one stops.
    assert (stopped.value.code, stopped.value.step) == (143, 15)
    assert checkpoints(tmp_path / "a") == [15]
    assert signal.getsignal(signal.SIGTERM) == before

    resumed = run(cfg, workdir=tmp_path / "a")
    whole = run(cfg, workdir=tmp_path / "b")
    for got, want in zip(host_leaves(resumed), host_leaves(whole), strict=True):
        np.testing.assert_array_equal(got, want)

    losses = [
        [(r["step"], r["train/loss"]) for r in rows(tmp_path / name)] for name in "ab"
    ]
    assert [step for step, _ in losses[0]] == ["5", "10", "15", "20", "25", "30"]
    assert losses[0] == losses[1]


def test_old_checkpoints_are_deleted(tmp_path: pathlib.Path) -> None:
    """Only the newest `keep_checkpoints` stay; None keeps them all.

    Args:
      tmp_path: holds both workdirs.
    """
    for keep, want in ((2, [15, 20]), (None, [5, 10, 15, 20])):
        triggers = Triggers(
            log=None, eval=None, checkpoint=Every(n=5), keep_checkpoints=keep
        )
        cfg = attrs.evolve(config(20), triggers=triggers)
        run(cfg, workdir=tmp_path / str(keep))
        assert checkpoints(tmp_path / str(keep)) == want


@attrs.frozen(kw_only=True)
class FiniteData:
    """The toy data's first `num_batches` batches."""

    # Batches in total.
    num_batches: int

    def train(self, *, seed: int, shard: Shard, start: int) -> Iterable[toy.ToyBatch]:
        """What is left of the batches.

        Args:
          seed: unused.
          shard: unused; the tests run one process.
          start: the first batch's number.

        Returns:
          Batches `[start, num_batches)`.
        """
        del seed, shard
        left = range(start, self.num_batches)
        return (next(toy.global_batches(i)) for i in left)

    def eval(self, *, shard: Shard) -> Mapping[str, Iterable[toy.ToyBatch]]:
        """No eval sets.

        Args:
          shard: unused.

        Returns:
          `{}`.
        """
        del shard
        return {}


def test_data_that_runs_out_is_saved_and_can_be_rerun(tmp_path: pathlib.Path) -> None:
    """The last state is saved, and a rerun with nothing left returns it.

    Args:
      tmp_path: the workdir.
    """
    cfg = ExperimentConfig(
        task=toy.ToyTask(),
        data=FiniteData(num_batches=10),
        loop=LoopConfig(num_steps=20, steps_per_call=5),
        triggers=Triggers(log=None, eval=None),
    )
    for _ in range(2):
        assert int(run(cfg, workdir=tmp_path).step) == 10
        assert checkpoints(tmp_path) == [10]


def test_no_data_at_all_is_an_error(tmp_path: pathlib.Path) -> None:
    """Empty data is refused with a message, not a bare StopIteration.

    Args:
      tmp_path: the workdir.
    """
    cfg = ExperimentConfig(
        task=toy.ToyTask(), data=FiniteData(num_batches=0), loop=config(5).loop
    )
    with pytest.raises(ValueError, match="no training batches"):
        run(cfg, workdir=tmp_path)
