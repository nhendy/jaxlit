"""`SupervisedTask`: a `Task` for "model, per-example loss, gradient step".

Most tasks differ only in their model, their loss and their metrics. This base
writes `init`, `train_step`, `eval_step`, `step_of` and `describe` from those,
so a subclass writes its settings, `model`, `inputs`, `loss` and `metrics`.
Its batches come from a separate `jaxlit.data.Data`:

    @attrs.frozen(kw_only=True)
    class Classify(SupervisedTask[Batch, jax.Array, jax.Array, Metrics]):
        hidden: tuple[int, ...] = (256,)
        optim: OptimConfig = OptimConfig(optimizer=AdamW(lr=Constant(value=1e-3)))

        @property
        def model(self): return LinenModel(module=Mlp(hidden=self.hidden))
        def inputs(self, batch): return batch.image
        def loss(self, logits, batch): return softmax_xent(logits, batch.label)
        def metrics(self, logits, batch, mask): ...

Anything else -- several models, RL, an EMA teacher, state beyond params --
subclasses `Task` directly.
"""

import abc

import attrs
import jax
import jax.numpy as jnp
import optax

from jaxlit.metrics import Metrics
from jaxlit.model import Model
from jaxlit.optim import OptimConfig
from jaxlit.state import TrainState
from jaxlit.task import Task
from jaxlit.types import NoExtra, PRNGKey, Variables

# The state of every `SupervisedTask`: params, optimizer state, step, key.
type SupervisedState = TrainState[Variables, NoExtra]


@attrs.frozen(kw_only=True)
class SupervisedTask[BatchT, InT, OutT, MetricsT: Metrics](
    Task[SupervisedState, BatchT, MetricsT, MetricsT], abc.ABC
):
    """Train `model` on the mean of `loss` with the optimizer `optim` describes.

    Type parameters: the batch, the model's input (`inputs(batch)`), its output,
    and the metrics, which train and eval share.
    """

    # The optimizer; a subclass usually gives it a default.
    optim: OptimConfig

    @property
    @abc.abstractmethod
    def model(self) -> Model[Variables, InT, OutT]:
        """The model, built from the task's settings.

        Returns:
          Typically `LinenModel(module=...)`.
        """

    @abc.abstractmethod
    def inputs(self, batch: BatchT) -> InT:
        """What the model reads from a batch.

        Args:
          batch: one batch.

        Returns:
          The model's input.
        """

    @abc.abstractmethod
    def loss(self, out: OutT, batch: BatchT) -> jax.Array:
        """Per-example loss; the gradient step minimizes its mean.

        Args:
          out: the model's output for `batch`.
          batch: the batch, for its targets.

        Returns:
          One loss per example; any shape, averaged over every element.
        """

    @abc.abstractmethod
    def metrics(self, out: OutT, batch: BatchT, mask: jax.Array | None) -> MetricsT:
        """Metrics of one batch.

        Args:
          out: the model's output for `batch`.
          batch: the batch.
          mask: `(b,)` True for real rows in eval, where the framework pads;
            None in training, where every row is real. Pass it to each clu
            metric.

        Returns:
          The batch's metrics.
        """

    @property
    def tx(self) -> optax.GradientTransformation:
        """The optimizer `optim` describes.

        Returns:
          The optax transform.
        """
        return self.optim.make()

    def learning_rate(self) -> optax.Schedule:
        """The optimizer's schedule, logged as `train/learning_rate`.

        Returns:
          `optim.schedule()`.
        """
        return self.optim.schedule()

    def init(self, rng: PRNGKey, example: BatchT) -> SupervisedState:
        """Fresh params and optimizer state.

        Args:
          rng: split for parameter init and the state's own key.
          example: supplies the input shapes.

        Returns:
          The step-0 state.
        """
        init_rng, rng = jax.random.split(rng)
        params = self.model.init(init_rng, self.inputs(example))
        return TrainState.create(params=params, tx=self.tx, rng=rng, extra=NoExtra())

    def train_step(
        self, state: SupervisedState, batch: BatchT
    ) -> tuple[SupervisedState, MetricsT]:
        """One optimizer step on the mean loss.

        Args:
          state: the state before the step.
          batch: one global batch.

        Returns:
          `(state, metrics)`: the updated state and the batch's metrics.
        """
        model = self.model

        def mean_loss(params: Variables) -> tuple[jax.Array, OutT]:
            """The batch's mean loss, with the model output as auxiliary output.

            Args:
              params: model parameters.

            Returns:
              `(loss, out)`.
            """
            out = model.apply(params, self.inputs(batch), train=True)
            return jnp.mean(self.loss(out, batch)), out

        grads, out = jax.grad(mean_loss, has_aux=True)(state.params)
        return state.apply_gradients(self.tx, grads), self.metrics(out, batch, None)

    def eval_step(
        self, state: SupervisedState, batch: BatchT, mask: jax.Array
    ) -> MetricsT:
        """Metrics of one eval batch, padding masked out.

        Args:
          state: the state to evaluate.
          batch: one global eval batch, possibly padded.
          mask: `(b,)` True for real rows.

        Returns:
          The batch's metrics.
        """
        out = self.model.apply(state.params, self.inputs(batch), train=False)
        return self.metrics(out, batch, mask)

    def describe(self, example: BatchT) -> str:
        """The model's per-layer table.

        Args:
          example: supplies the input shapes.

        Returns:
          The model's `tabulate`.
        """
        return self.model.tabulate(self.inputs(example))

    def step_of(self, state: SupervisedState) -> jax.Array:
        """The state's step count.

        Args:
          state: a training state.

        Returns:
          `state.step`.
        """
        return state.step
