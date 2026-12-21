"""MNIST classification: the smallest complete `Task`."""

import pathlib
from collections.abc import Iterable, Mapping

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from clu import metrics as clu_metrics
from flax import struct

from examples.mnist import data
from examples.mnist.data import MnistBatch
from jaxlit.distributed import Shard
from jaxlit.metrics import Metrics
from jaxlit.model import LinenModel
from jaxlit.nn.mlp import MLPConfig
from jaxlit.optim import AdamW, Constant, OptimConfig
from jaxlit.state import TrainState
from jaxlit.task import Task
from jaxlit.types import NoExtra, PRNGKey, Variables

# The digits.
NUM_CLASSES = 10


class Classifier(nn.Module):
    """Flattens images and runs `jaxlit.nn.mlp.MLP`."""

    # The MLP applied to flattened images.
    mlp: MLPConfig

    @nn.compact
    def __call__(self, image: jax.Array, *, train: bool) -> jax.Array:
        """Flatten each image and classify it.

        Args:
          image: `(b, 28, 28, 1)` images.
          train: forwarded to the MLP (batch norm, if configured).

        Returns:
          `(b, 10)` logits.
        """
        return self.mlp.make(NUM_CLASSES)(
            image.reshape(image.shape[0], -1), train=train
        )


@struct.dataclass
class MnistMetrics(Metrics):
    """Cross-entropy and accuracy."""

    # Mean cross-entropy.
    loss: clu_metrics.Average
    # Fraction of correct argmax predictions.
    accuracy: clu_metrics.Accuracy


type MnistState = TrainState[Variables, NoExtra]


@attrs.frozen(kw_only=True)
class MnistTask(Task[MnistState, MnistBatch, MnistMetrics, MnistMetrics]):
    """Softmax classification of MNIST digits."""

    # The classifier's hidden layers.
    mlp: MLPConfig = MLPConfig(hidden=(512, 256), norm="layer", activation="relu")
    # The optimizer.
    optim: OptimConfig = OptimConfig(optimizer=AdamW(lr=Constant(value=1e-3)))
    # Training examples per batch, per process.
    batch_size: int = attrs.field(default=128, validator=attrs.validators.gt(0))
    # Eval examples per batch, per process.
    eval_batch_size: int = attrs.field(default=1000, validator=attrs.validators.gt(0))
    # Where `mnist.npz` lives; downloaded there on first use.
    data_dir: pathlib.Path = attrs.field(
        default=data.DEFAULT_DIR, converter=pathlib.Path
    )

    @property
    def model(self) -> LinenModel[jax.Array, jax.Array]:
        """The classifier: an MLP over flattened images.

        Returns:
          The model.
        """
        return LinenModel(module=Classifier(mlp=self.mlp))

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

    def train_data(self, *, seed: int, shard: Shard) -> Iterable[MnistBatch]:
        """The training split: shuffled, endless, this process's rows.

        Args:
          seed: seeds the shuffle.
          shard: which rows this process reads.

        Returns:
          The batches.
        """
        return data.batches(
            data.load(data.Split.TRAIN, self.data_dir),
            batch_size=self.batch_size,
            seed=seed,
            training=True,
            shard=shard,
        )

    def eval_data(self, *, shard: Shard) -> Mapping[str, Iterable[MnistBatch]]:
        """The test split, one ordered pass, as the `test` eval set.

        Args:
          shard: which rows this process reads.

        Returns:
          `{"test": batches}`.
        """
        test = data.batches(
            data.load(data.Split.TEST, self.data_dir),
            batch_size=self.eval_batch_size,
            seed=0,
            training=False,
            shard=shard,
        )
        return {"test": test}

    def init(self, rng: PRNGKey, example: MnistBatch) -> MnistState:
        """Fresh params and optimizer state.

        Args:
          rng: split for parameter init and the state's own key.
          example: supplies the image shape.

        Returns:
          The step-0 state.
        """
        init_rng, rng = jax.random.split(rng)
        params = self.model.init(init_rng, jnp.asarray(example.image))
        return TrainState.create(params=params, tx=self.tx, rng=rng, extra=NoExtra())

    def _metrics(
        self, logits: jax.Array, batch: MnistBatch, mask: jax.Array | None = None
    ) -> MnistMetrics:
        """Loss and accuracy of `logits` against the batch's labels.

        Args:
          logits: `(b, 10)` predictions.
          batch: images `(b, 28, 28, 1)` and labels `(b,)`.
          mask: `(b,)` True for real rows; None counts every row.

        Returns:
          The metrics.
        """
        labels = jnp.asarray(batch.label)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
        return MnistMetrics(
            loss=clu_metrics.Average.from_model_output(loss, mask=mask),
            accuracy=clu_metrics.Accuracy.from_model_output(
                logits=logits, labels=labels, mask=mask
            ),
        )

    def train_step(
        self, state: MnistState, batch: MnistBatch
    ) -> tuple[MnistState, MnistMetrics]:
        """One optimizer step on the mean cross-entropy.

        Args:
          state: the state before the step.
          batch: images `(b, 28, 28, 1)` and labels `(b,)`.

        Returns:
          `(state, metrics)`: the updated state and the batch's metrics.
        """

        def loss_fn(params: Variables) -> tuple[jax.Array, jax.Array]:
            """Mean cross-entropy of the batch, with the logits as auxiliary output.

            Args:
              params: model parameters.

            Returns:
              `(loss, logits)`.
            """
            logits = self.model.apply(params, jnp.asarray(batch.image), train=True)
            labels = jnp.asarray(batch.label)
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
            return loss.mean(), logits

        grads, logits = jax.grad(loss_fn, has_aux=True)(state.params)
        return state.apply_gradients(self.tx, grads), self._metrics(logits, batch)

    def eval_step(
        self, state: MnistState, batch: MnistBatch, mask: jax.Array
    ) -> MnistMetrics:
        """Metrics of one eval batch, padding masked out.

        Args:
          state: the state to evaluate.
          batch: images `(b, 28, 28, 1)` and labels `(b,)`.
          mask: `(b,)` True for real rows.

        Returns:
          The batch's metrics.
        """
        logits = self.model.apply(state.params, jnp.asarray(batch.image), train=False)
        return self._metrics(logits, batch, mask)

    def describe(self, example: MnistBatch) -> str:
        """The classifier's per-layer table.

        Args:
          example: supplies the image shape.

        Returns:
          Flax's tabulated summary.
        """
        return self.model.tabulate(jnp.asarray(example.image))

    def step_of(self, state: MnistState) -> jax.Array:
        """The state's step count.

        Args:
          state: a training state.

        Returns:
          `state.step`.
        """
        return state.step
