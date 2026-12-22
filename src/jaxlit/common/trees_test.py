"""Tests for `jaxlit.common.trees`."""

import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.common.trees import moving_average


def test_moving_average_blends_every_leaf_by_decay() -> None:
    """Each leaf moves `1 - decay` of the way to the new value."""
    average = {"w": jnp.zeros(3), "b": jnp.full((), 4.0)}
    new = {"w": jnp.ones(3), "b": jnp.zeros(())}
    got = moving_average(average, new, 0.75)
    np.testing.assert_allclose(got["w"], np.full(3, 0.25))
    np.testing.assert_allclose(got["b"], 3.0)


def test_moving_average_rejects_mismatched_trees() -> None:
    """Average and new value must have the same structure."""
    with pytest.raises(ValueError):
        moving_average({"w": jnp.zeros(3)}, {"v": jnp.zeros(3)}, 0.5)
