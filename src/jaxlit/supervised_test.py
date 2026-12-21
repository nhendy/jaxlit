"""`SupervisedTask` and `assert_overfits` on a tiny regression problem."""

import attrs
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from clu import metrics as clu_metrics
from flax import struct

from jaxlit.metrics import Metrics
from jaxlit.model import LinenModel
from jaxlit.optim import AdamW, Constant, OptimConfig
from jaxlit.supervised import SupervisedTask
from jaxlit.testing import toy
from jaxlit.testing.overfit import assert_overfits


@struct.dataclass
class LossOnly(Metrics):
    """Mean squared error."""

    # Mean squared error.
    loss: clu_metrics.Average


@attrs.frozen(kw_only=True)
class Regress(SupervisedTask[toy.ToyBatch, jax.Array, jax.Array, LossOnly]):
    """The toy regression, written as a `SupervisedTask`."""

    optim: OptimConfig = OptimConfig(optimizer=AdamW(lr=Constant(value=1e-2)))

    @property
    def model(self) -> LinenModel[jax.Array, jax.Array]:
        """The toy MLP.

        Returns:
          The model.
        """
        return LinenModel(module=toy.Mlp())

    def inputs(self, batch: toy.ToyBatch) -> jax.Array:
        """The inputs.

        Args:
          batch: inputs and targets.

        Returns:
          `(b, IN)` inputs.
        """
        return jnp.asarray(batch.x)

    def loss(self, out: jax.Array, batch: toy.ToyBatch) -> jax.Array:
        """Squared error per example and output.

        Args:
          out: `(b, OUT)` predictions.
          batch: supplies the targets.

        Returns:
          `(b, OUT)` squared errors.
        """
        return (out - jnp.asarray(batch.y)) ** 2

    def metrics(
        self, out: jax.Array, batch: toy.ToyBatch, mask: jax.Array | None
    ) -> LossOnly:
        """Mean squared error.

        Args:
          out: `(b, OUT)` predictions.
          batch: supplies the targets.
          mask: `(b,)` True for real rows, or None.

        Returns:
          The metrics.
        """
        per_example = self.loss(out, batch).mean(axis=-1)
        return LossOnly(
            loss=clu_metrics.Average.from_model_output(per_example, mask=mask)
        )


def batch() -> toy.ToyBatch:
    """Sixteen fixed examples: small enough to memorize.

    Returns:
      The batch.
    """
    return toy.eval_batches(toy.eval_set(), 16)[0]


def test_learns_one_batch() -> None:
    """The provided steps drive the loss down on the batch they train on."""
    value = assert_overfits(Regress(), batch(), steps=200, metric="loss", at_most=0.05)
    assert 0 <= value <= 0.05


def test_learning_rate_is_the_optimizers_schedule() -> None:
    """The base logs the schedule its `optim` describes."""
    assert np.asarray(Regress().learning_rate()(0)) == 1e-2


def test_an_unmet_bound_fails() -> None:
    """Too few steps to learn: the assertion names the metric and its value."""
    with pytest.raises(AssertionError, match=r"loss=.* > 1e-06"):
        assert_overfits(Regress(), batch(), steps=10, metric="loss", at_most=1e-6)
    with pytest.raises(AssertionError, match=r"loss=.* < 1000"):
        assert_overfits(Regress(), batch(), steps=10, metric="loss", at_least=1000.0)


def test_needs_a_bound() -> None:
    """No bound is a mistake in the test itself."""
    with pytest.raises(ValueError, match="at_least or at_most"):
        assert_overfits(Regress(), batch(), steps=10, metric="loss")
