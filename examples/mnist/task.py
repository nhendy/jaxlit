"""MNIST classification: the smallest complete `SupervisedTask`."""

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from clu import metrics as clu_metrics
from flax import struct

from examples.mnist.data import MnistBatch
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.metrics import Metrics
from jaxlit.model import LinenModel
from jaxlit.optim import AdamW, Constant, OptimConfig
from jaxlit.supervised import SupervisedTask

# The digits.
NUM_CLASSES = 10


class Classifier(nn.Module):
    """Flattens images and runs `jaxlit.common.nn.mlp.MLP`."""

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


@attrs.frozen(kw_only=True)
class MnistTask(SupervisedTask[MnistBatch, jax.Array, jax.Array, MnistMetrics]):
    """Softmax classification of MNIST digits; `data.MnistData` feeds it."""

    # The classifier's hidden layers.
    mlp: MLPConfig = MLPConfig(hidden=(512, 256), norm="layer", activation="relu")
    # The optimizer.
    optim: OptimConfig = OptimConfig(optimizer=AdamW(lr=Constant(value=1e-3)))

    @property
    def model(self) -> LinenModel[jax.Array, jax.Array]:
        """The classifier: an MLP over flattened images.

        Returns:
          The model.
        """
        return LinenModel(module=Classifier(mlp=self.mlp))

    def inputs(self, batch: MnistBatch) -> jax.Array:
        """The images.

        Args:
          batch: images `(b, 28, 28, 1)` and labels `(b,)`.

        Returns:
          The images as a device array.
        """
        return jnp.asarray(batch.image)

    def loss(self, out: jax.Array, batch: MnistBatch) -> jax.Array:
        """Per-example cross-entropy.

        Args:
          out: `(b, 10)` logits.
          batch: supplies the `(b,)` labels.

        Returns:
          `(b,)` losses.
        """
        return optax.softmax_cross_entropy_with_integer_labels(
            out, jnp.asarray(batch.label)
        )

    def metrics(
        self, out: jax.Array, batch: MnistBatch, mask: jax.Array | None
    ) -> MnistMetrics:
        """Loss and accuracy of the logits against the labels.

        Args:
          out: `(b, 10)` logits.
          batch: supplies the `(b,)` labels.
          mask: `(b,)` True for real rows; None counts every row.

        Returns:
          The metrics.
        """
        return MnistMetrics(
            loss=clu_metrics.Average.from_model_output(
                self.loss(out, batch), mask=mask
            ),
            accuracy=clu_metrics.Accuracy.from_model_output(
                logits=out, labels=jnp.asarray(batch.label), mask=mask
            ),
        )
