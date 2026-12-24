"""A small MLP regression task whose runs are cheap to compare across layouts.

Shared by the in-process reference run and the fake-device worker processes,
so both sides train the *same* task on the *same* global batches.
"""

import itertools
import tempfile
from collections.abc import Iterable, Iterator, Mapping

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from clu import metrics as clu_metrics
from flax import struct

from jaxlit.callbacks import AtEnd, evaluate
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.distributed import (
    Fsdp,
    MeshConfig,
    Partitioner,
    Replicated,
    Shard,
    StateSharding,
)
from jaxlit.loop import fit
from jaxlit.metrics import Metrics
from jaxlit.model import LinenModel
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import run as run_experiment
from jaxlit.state import TrainState
from jaxlit.task import Task
from jaxlit.types import HostOrDeviceArray, NoExtra, PRNGKey, Variables

IN, HIDDEN, OUT = 16, 256, 4
GLOBAL_BATCH = 16
EVAL_EXAMPLES = 37


@attrs.frozen(kw_only=True)
class ToyConfig:
    """Config of the toy task."""

    # Hidden units.
    hidden: int = HIDDEN


@struct.dataclass
class ToyBatch:
    """Inputs and regression targets."""

    # `(b, IN)` inputs.
    x: HostOrDeviceArray
    # `(b, OUT)` targets.
    y: HostOrDeviceArray


@struct.dataclass
class ToyMetrics(Metrics):
    """Mean squared error, train and eval alike."""

    # Mean squared error.
    loss: clu_metrics.Average


type ToyState = TrainState[Variables, NoExtra]


class Mlp(nn.Module):
    """One tanh hidden layer of `HIDDEN` units, `OUT` linear outputs."""

    @nn.compact
    def __call__(self, x: jax.Array, *, train: bool) -> jax.Array:
        """Predict targets.

        Args:
          x: `(b, IN)` inputs.
          train: unused; the net behaves the same in training.

        Returns:
          `(b, OUT)` predictions.
        """
        return nn.Dense(OUT)(nn.tanh(nn.Dense(HIDDEN)(x)))


@attrs.frozen(kw_only=True)
class ToyTask(Task[ToyState, ToyBatch, ToyMetrics, ToyMetrics]):
    """Regress `sin(x @ w)` with an MLP and Adam; small enough for any layout."""

    # The MLP.
    model: LinenModel[jax.Array, jax.Array] = LinenModel(module=Mlp())
    # Adam, lr 1e-2.
    tx: optax.GradientTransformation = attrs.field(
        factory=lambda: optax.adam(1e-2), eq=False
    )

    def init(self, rng: PRNGKey, example: ToyBatch) -> ToyState:
        """Fresh params and Adam state.

        Args:
          rng: key for parameter init; also stored as the state's key.
          example: supplies the input shape.

        Returns:
          The step-0 state.
        """
        params = self.model.init(rng, jnp.asarray(example.x))
        return TrainState.create(params=params, tx=self.tx, rng=rng, extra=NoExtra())

    def _sq(self, params: Variables, batch: ToyBatch) -> jax.Array:
        """Per-example squared error.

        Args:
          params: model parameters.
          batch: `(b, IN)` inputs and `(b, OUT)` targets.

        Returns:
          `(b,)` mean squared error over outputs.
        """
        pred = self.model.apply(params, jnp.asarray(batch.x), train=True)
        return jnp.mean((pred - jnp.asarray(batch.y)) ** 2, axis=-1)

    def train_step(
        self, state: ToyState, batch: ToyBatch
    ) -> tuple[ToyState, ToyMetrics]:
        """One Adam step on the batch's mean squared error.

        Args:
          state: the state before the step.
          batch: one global batch.

        Returns:
          `(state, metrics)`: the updated state and the batch's loss.
        """
        loss, grads = jax.value_and_grad(lambda p: self._sq(p, batch).mean())(
            state.params
        )
        metrics = ToyMetrics(loss=clu_metrics.Average.from_model_output(loss))
        return state.apply_gradients(self.tx, grads), metrics

    def eval_step(
        self, state: ToyState, batch: ToyBatch, mask: jax.Array
    ) -> ToyMetrics:
        """Masked mean squared error of one eval batch.

        Args:
          state: the state to evaluate.
          batch: one global eval batch, possibly padded.
          mask: `(b,)` True for real rows.

        Returns:
          The loss over real rows.
        """
        loss = self._sq(state.params, batch)
        return ToyMetrics(loss=clu_metrics.Average.from_model_output(loss, mask=mask))


def _data(seed: int, n: int) -> ToyBatch:
    """`n` examples of `y = sin(x @ w)`, `w` fixed across seeds.

    Args:
      seed: seeds `x`.
      n: number of examples.

    Returns:
      `(n, IN)` float32 inputs and `(n, OUT)` targets.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, IN)).astype(np.float32)
    w = np.random.default_rng(1234).normal(size=(IN, OUT)).astype(np.float32)
    return ToyBatch(x=x, y=np.sin(x @ w))


def global_batches(start: int = 0) -> Iterator[ToyBatch]:
    """The same infinite sequence of global batches on every process.

    Args:
      start: the first batch's number.

    Returns:
      Batches of `GLOBAL_BATCH` examples, batch i seeded with i.
    """
    for i in itertools.count(start):
        yield _data(i, GLOBAL_BATCH)


def local_slice(batch: ToyBatch, index: int, count: int) -> ToyBatch:
    """Process `index`'s contiguous rows of a global batch.

    Args:
      batch: a global batch.
      index: this process's index.
      count: the number of processes; must divide the batch size.

    Returns:
      Rows `[index * n, (index + 1) * n)`, `n = batch size / count`.
    """
    n = np.shape(batch.x)[0] // count
    return jax.tree.map(lambda a: a[index * n : (index + 1) * n], batch)


def eval_set() -> ToyBatch:
    """The fixed eval set.

    Returns:
      `EVAL_EXAMPLES` examples, seeded apart from the training data.
    """
    return _data(10_000, EVAL_EXAMPLES)


def eval_batches(set_: ToyBatch, size: int) -> tuple[ToyBatch, ...]:
    """Split a set into consecutive batches.

    Args:
      set_: the examples.
      size: rows per batch; the last batch may be shorter.

    Returns:
      The batches, in order.
    """
    n = np.shape(set_.x)[0]
    return tuple(
        jax.tree.map(lambda a, i=i: a[i : i + size], set_) for i in range(0, n, size)
    )


@attrs.frozen(kw_only=True)
class ToyData:
    """The toy batches as a `jaxlit.data.Data`, for `jaxlit.run.run`."""

    # Rows per eval batch.
    eval_batch_size: int = attrs.field(default=8, validator=attrs.validators.gt(0))

    def train(self, *, seed: int, shard: Shard, start: int) -> Iterable[ToyBatch]:
        """This process's rows of `global_batches`.

        Args:
          seed: unused; the toy batches are fixed.
          shard: which rows this process reads.
          start: the first batch's number.

        Returns:
          Endless batches.
        """
        del seed
        return (local_slice(b, shard.index, shard.count) for b in global_batches(start))

    def eval(self, *, shard: Shard) -> Mapping[str, Iterable[ToyBatch]]:
        """Two named eval sets of `eval_set`: all of it, and its first two batches.

        Args:
          shard: which rows this process reads; eval splits by contiguous rows.

        Returns:
          `val` and `test`.
        """
        set_ = eval_set()
        n = np.shape(set_.x)[0]
        lo, hi = n * shard.index // shard.count, n * (shard.index + 1) // shard.count
        batches = eval_batches(
            jax.tree.map(lambda a: a[lo:hi], set_), self.eval_batch_size
        )
        return {"val": batches, "test": batches[:2]}


@attrs.frozen(kw_only=True)
class ToyResult:
    """What a run produced, for comparing layouts."""

    # Final parameters, in tree order.
    leaves: tuple[np.ndarray, ...] = attrs.field(eq=False)
    # Mean squared error on the eval set.
    eval_loss: float
    # Eval examples counted; checks padding was masked.
    eval_count: int
    # Each parameter's partition spec, as a string.
    specs: tuple[str, ...]


def flat_params(state: ToyState) -> tuple[np.ndarray, ...]:
    """The state's parameters as host arrays.

    Args:
      state: a training state.

    Returns:
      Each parameter leaf as NumPy, in tree order.
    """
    return tuple(np.asarray(x) for x in jax.tree.leaves(state.params))


def run(
    mesh: MeshConfig, sharding: StateSharding[ToyState], num_steps: int = 20
) -> ToyResult:
    """Train single-process on whatever devices exist; evaluate on the full set.

    Args:
      mesh: the mesh shape.
      sharding: how the state is laid out.
      num_steps: train steps, 5 per compiled call.

    Returns:
      Final params, eval loss and count, and each parameter's partition spec.
    """
    partitioner = Partitioner.create(mesh)
    task = ToyTask()
    state = fit(
        task,
        config=LoopConfig(num_steps=num_steps, steps_per_call=5),
        train=global_batches(),
        partitioner=partitioner,
        sharding=sharding,
    )
    result = evaluate(task, state, eval_batches(eval_set(), 8), partitioner=partitioner)
    return ToyResult(
        leaves=flat_params(state),
        eval_loss=float(result.loss.compute()),
        eval_count=int(result.loss.count),
        specs=specs(state),
    )


def specs(state: ToyState) -> tuple[str, ...]:
    """Each parameter's partition spec, as text.

    Args:
      state: a state on the mesh.

    Returns:
      One spec per parameter leaf.
    """
    return tuple(str(x.sharding.spec) for x in jax.tree.leaves(state.params))


def _pack(result: ToyResult) -> tuple[np.ndarray, ...]:
    """A result as a tuple of arrays, for `np.savez`.

    Args:
      result: the run's result.

    Returns:
      `(device count, eval loss, eval count, specs, *param leaves)`.
    """
    return (
        np.asarray(len(jax.devices())),
        np.asarray(result.eval_loss),
        np.asarray(result.eval_count),
        np.asarray(result.specs),
        *result.leaves,
    )


def unpack(arrays: tuple[np.ndarray, ...]) -> tuple[int, ToyResult]:
    """Invert `_pack`.

    Args:
      arrays: the arrays `_pack` returned, as loaded back.

    Returns:
      `(device count, result)`.
    """
    devices, loss, count, specs, *leaves = arrays
    return int(devices), ToyResult(
        leaves=tuple(leaves),
        eval_loss=float(loss),
        eval_count=int(count),
        specs=tuple(str(s) for s in specs),
    )


def dp() -> tuple[np.ndarray, ...]:
    """Pure data parallelism over every device.

    Returns:
      The packed result.
    """
    return _pack(run(MeshConfig(), Replicated()))


def fsdp() -> tuple[np.ndarray, ...]:
    """2-way data x 4-way FSDP (needs 8 devices).

    Returns:
      The packed result.
    """
    return _pack(run(MeshConfig(data=2, fsdp=4), Fsdp(min_size=1024)))


def resume_config(
    num_steps: int, parallelism: ParallelismConfig
) -> ExperimentConfig[ToyTask, ToyData]:
    """The toy experiment, checkpointing at the end and logging nothing.

    Args:
      num_steps: train steps; a run past a checkpoint resumes from it.
      parallelism: the mesh and the state's sharding.

    Returns:
      The config.
    """
    return ExperimentConfig(
        task=ToyTask(),
        data=ToyData(),
        loop=LoopConfig(num_steps=num_steps, steps_per_call=5),
        triggers=Triggers(log=None, eval=None, checkpoint=AtEnd()),
        parallelism=parallelism,
    )


def reshard() -> tuple[np.ndarray, ...]:
    """10 steps under 2x4 data x FSDP, then resumed to 20 under data parallelism.

    Needs 8 devices.

    Returns:
      `(final step, specs after the FSDP run, specs after the resumed run,
      *final param leaves)`.
    """
    fsdp = ParallelismConfig(
        mesh=MeshConfig(data=2, fsdp=4), sharding=Fsdp(min_size=1024)
    )
    with tempfile.TemporaryDirectory() as workdir:
        first = run_experiment(resume_config(10, fsdp), workdir=workdir)
        before = specs(first)
        second = run_experiment(resume_config(20, ParallelismConfig()), workdir=workdir)
    return (
        np.asarray(int(second.step)),
        np.asarray(before),
        np.asarray(specs(second)),
        *flat_params(second),
    )
