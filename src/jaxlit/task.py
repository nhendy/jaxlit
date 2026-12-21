"""The interface every project implements."""

import abc
from collections.abc import Iterable, Mapping

import attrs
import jax
import optax

from jaxlit.distributed import Shard
from jaxlit.types import PRNGKey


@attrs.frozen(kw_only=True)
class Task[StateT, BatchT, MetricsT, EvalMetricsT](abc.ABC):
    """A training problem: how to build state, take a step, and evaluate.

    Subclasses must be `@attrs.frozen(kw_only=True)`. The task is its own
    config: its fields are its settings (layer sizes, batch size, an
    `OptimConfig`), plain data that `config.yaml` records and `--set` changes.
    Live objects built from them (a linen module, an optax transform) are
    properties, not fields.

    Two kinds of method:

    * Step methods -- `init`, `train_step`, `eval_step`, `step_of` -- are pure
      and jit-safe: no I/O, no python side effects, no branching on array
      values. The framework jits and scans them; it never calls them eagerly
      on a hot path.
    * Data methods -- `train_data`, `eval_data` -- are plain host-side Python,
      called once per run by `jaxlit.run.run` before anything is compiled.
      `jaxlit.loop.fit` takes its batches as an argument instead, so a task
      driven by `fit` alone need not define them.
    """

    def train_data(self, *, seed: int, shard: Shard) -> Iterable[BatchT]:
        """Training batches for this process; read once per run, on the host.

        Typically endless and shuffled. Each batch is this process's slice of
        the global batch (`shard` says which); a task that makes its own data
        on device yields `itertools.repeat(NoBatch())`.

        Args:
          seed: `LoopConfig.seed`; seeds shuffling.
          shard: which slice of the data this process reads.

        Returns:
          The batches.

        Raises:
          NotImplementedError: unless the subclass defines it; `run` needs it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} defines no train_data; jaxlit.run needs one"
        )

    def eval_data(self, *, shard: Shard) -> Mapping[str, Iterable[BatchT]]:
        """Named eval sets for this process; read once per run, on the host.

        Each set must be re-iterable (a tuple, a Grain dataset), not a
        generator: it is passed over afresh on every evaluation. Its metrics
        are logged as `eval/<name>/...`. The default is no eval sets.

        Args:
          shard: which slice of the data this process reads.

        Returns:
          Eval sets by name.
        """
        return {}

    def learning_rate(self) -> optax.Schedule | None:
        """The learning rate by step, logged as `train/learning_rate`.

        The default is None, logging none.

        Returns:
          Typically `self.optim.schedule()`, or None.
        """
        return None

    @abc.abstractmethod
    def init(self, rng: PRNGKey, example: BatchT) -> StateT:
        """Fresh state.

        Args:
          rng: key for parameter init and any other randomness in the state.
          example: a batch; supplies shapes only, its values are unused.

        Returns:
          The step-0 state.
        """

    @abc.abstractmethod
    def train_step(self, state: StateT, batch: BatchT) -> tuple[StateT, MetricsT]:
        """One step of training.

        Args:
          state: the current state; its buffers may be donated.
          batch: one global batch.

        Returns:
          `(state, metrics)`: the state after the step, and its training metrics.
        """

    @abc.abstractmethod
    def eval_step(self, state: StateT, batch: BatchT, mask: jax.Array) -> EvalMetricsT:
        """Metrics for one eval batch. Merged across batches by the framework.

        Args:
          state: the state to evaluate; not modified.
          batch: one global eval batch, possibly padded.
          mask: `(b,)` bool: False rows are padding the framework added so every
            device and every host sees equal-shaped batches
            (`jaxlit.distributed.Partitioner.eval_batches`). Pass it to each clu
            metric -- `Average.from_model_output(loss, mask=mask)` -- and eval
            counts every real example exactly once. A leafless batch (`NoBatch`)
            is never padded and gets a `(0,)` mask.

        Returns:
          This batch's metrics.
        """

    def describe(self, example: BatchT) -> str | None:
        """A human-readable model summary, logged once when `fit` starts.

        Typically `self.model.tabulate(<model input built from example>)`. The
        default is nothing; parameter and FLOP totals are logged regardless.

        Args:
          example: a batch; supplies shapes only.

        Returns:
          The summary, or None to log none.
        """
        return None

    @abc.abstractmethod
    def step_of(self, state: StateT) -> jax.Array:
        """The number of `train_step` calls `state` has seen; the loop resumes here.

        Args:
          state: a training state.

        Returns:
          Scalar int step count.
        """
