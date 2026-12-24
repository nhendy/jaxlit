"""MNIST task on synthetic data: no download, seconds on CPU."""

import csv
import itertools
import pathlib
from collections.abc import Iterable, Mapping

import attrs
import numpy as np
import pytest

from examples.mnist import data
from examples.mnist.data import MnistData
from examples.mnist.presets import Preset
from examples.mnist.task import MnistTask
from jaxlit.callbacks import AtEnd, Every, evaluate
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.distributed import Shard
from jaxlit.loop import fit
from jaxlit.optim import AdamW, Constant, OptimConfig
from jaxlit.run import run
from jaxlit.testing.overfit import assert_overfits


def synthetic(n: int = 64) -> data.MnistArrays:
    """Random images with random labels.

    Args:
      n: number of examples.

    Returns:
      The arrays.
    """
    rng = np.random.default_rng(0)
    return data.MnistArrays(
        images=rng.uniform(size=(n, 28, 28, 1)).astype(np.float32),
        labels=rng.integers(0, 10, size=n).astype(np.int32),
    )


def test_pipeline_yields_typed_batches() -> None:
    """Training batches are full; eval ends with a short batch."""
    train = data.batches(synthetic(), batch_size=16, seed=0, training=True)
    batch = next(iter(train))
    assert isinstance(batch, data.MnistBatch)
    assert batch.image.shape == (16, 28, 28, 1)
    test = data.batches(synthetic(40), batch_size=16, seed=0, training=False)
    assert [b.label.shape[0] for b in test] == [16, 16, 8]


@pytest.mark.parametrize("count", [1, 2, 4])
def test_global_batches_do_not_depend_on_processes(count: int) -> None:
    """Every global batch holds the same examples for any process count, and
    `start` continues the same stream, also into later epochs.

    Args:
      count: processes that share the reading.
    """
    arrays = data.MnistArrays(
        images=np.zeros((64, 28, 28, 1), np.float32), labels=np.arange(64)
    )

    def seen(count: int, start: int) -> list[list[int]]:
        """The examples of global batches `[start, 7)`, 64 / 16 = 4 an epoch.

        Args:
          count: number of processes.
          start: the first batch.

        Returns:
          Each batch's labels, sorted.
        """
        parts = [
            data.batches(
                arrays,
                batch_size=16,
                seed=0,
                training=True,
                shard=Shard(index=i, count=count),
                start=start,
            )
            for i in range(count)
        ]
        joined = itertools.islice(zip(*parts, strict=True), 7 - start)
        return [sorted(np.concatenate([b.label for b in bs]).tolist()) for bs in joined]

    whole = seen(1, 0)
    assert len({tuple(b) for b in whole}) == 7
    assert seen(count, 0) == whole
    assert seen(count, 5) == whole[5:]


def test_batch_shapes_are_checked() -> None:
    """Mismatched image and label counts are rejected."""
    with pytest.raises(ValueError):
        data.MnistBatch(image=np.zeros((4, 28, 28, 1)), label=np.zeros(3))


def test_memorizes_a_small_set() -> None:
    """A small MLP memorizes 64 examples, and eval counts each once."""
    arrays = synthetic()
    task = MnistTask(
        mlp=MLPConfig(hidden=(64,), norm="layer", activation="relu"),
        optim=OptimConfig(optimizer=AdamW(lr=Constant(value=1e-2))),
    )
    train = data.batches(arrays, batch_size=32, seed=0, training=True)
    state = fit(task, config=LoopConfig(num_steps=100, steps_per_call=10), train=train)

    test = data.batches(arrays, batch_size=32, seed=0, training=False)
    result = evaluate(task, state, test)
    assert float(result.accuracy.compute()) == 1.0
    # Eval saw every example exactly once.
    assert int(result.accuracy.count) == len(arrays)


@attrs.frozen(kw_only=True)
class SyntheticMnistData:
    """64 random examples in MNIST's shapes: the same task, other data."""

    def train(
        self, *, seed: int, shard: Shard, start: int
    ) -> Iterable[data.MnistBatch]:
        """Shuffled batches of the 64 examples.

        Args:
          seed: seeds the shuffle.
          shard: which rows this process reads.
          start: batches already trained on.

        Returns:
          Endless batches.
        """
        return data.batches(
            synthetic(),
            batch_size=32,
            seed=seed,
            training=True,
            shard=shard,
            start=start,
        )

    def eval(self, *, shard: Shard) -> Mapping[str, Iterable[data.MnistBatch]]:
        """The same 64 examples, one pass.

        Args:
          shard: which rows this process reads.

        Returns:
          `{"test": batches}`.
        """
        return {
            "test": data.batches(
                synthetic(), batch_size=32, seed=0, training=False, shard=shard
            )
        }


def test_run_end_to_end(tmp_path: pathlib.Path) -> None:
    """`run` trains the task on the config's data and logs its eval set by name.

    Args:
      tmp_path: the workdir.
    """
    cfg = ExperimentConfig(
        task=MnistTask(
            mlp=MLPConfig(hidden=(64,), norm="layer", activation="relu"),
            optim=OptimConfig(optimizer=AdamW(lr=Constant(value=1e-2))),
        ),
        data=SyntheticMnistData(),
        loop=LoopConfig(num_steps=100, steps_per_call=10),
        triggers=Triggers(log=Every(n=50), eval=Every(n=100), checkpoint=AtEnd()),
    )
    state = run(cfg, workdir=tmp_path)
    assert int(state.step) == 100
    with (tmp_path / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    evals = [r for r in rows if r["eval/test/accuracy"]]
    assert float(evals[-1]["eval/test/accuracy"]) == 1.0
    # The task's schedule reaches the logs.
    assert [
        float(r["train/learning_rate"]) for r in rows if r["train/learning_rate"]
    ] == [
        1e-2,
        1e-2,
    ]


def test_presets_are_mnist_configs() -> None:
    """Every preset holds a full config of this task, and they all differ."""
    assert len(Preset) >= 2
    for preset in Preset:
        assert isinstance(preset.value.task, MnistTask)
        assert isinstance(preset.value.data, MnistData)


def test_overfits_with_the_helper() -> None:
    """What a new project's first test looks like: `assert_overfits` on one batch."""
    arrays = synthetic(32)
    batch = data.MnistBatch(image=arrays.images, label=arrays.labels)
    assert_overfits(
        MnistTask(
            mlp=MLPConfig(hidden=(64,), norm="layer", activation="relu"),
            optim=OptimConfig(optimizer=AdamW(lr=Constant(value=1e-2))),
        ),
        batch,
        steps=100,
        metric="accuracy",
        at_least=0.99,
    )
