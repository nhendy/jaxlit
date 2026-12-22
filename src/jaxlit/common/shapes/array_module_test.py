"""`xnp_for`: dispatch on numpy vs jax, and strict rejection of non-arrays."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.common.shapes.array_module import xnp_for

NON_ARRAYS = [1.0, 3, True, None, "a", [1.0, 2.0], (1.0,), {"x": 1.0}]


@pytest.mark.parametrize(
    ("arrays", "expected"),
    [
        ((np.zeros(2),), np),
        ((np.float32(1.0),), np),
        ((jnp.zeros(2),), jnp),
        ((np.zeros(2), jnp.zeros(2)), jnp),
        ((jnp.zeros(2), np.zeros(2)), jnp),
    ],
    ids=["numpy", "numpy-scalar", "jax", "numpy-then-jax", "jax-then-numpy"],
)
def test_dispatches_on_the_first_jax_array(
    arrays: tuple[np.ndarray | jax.Array, ...], expected: object
) -> None:
    """Any jax array makes the module `jax.numpy`; otherwise it is numpy.

    Args:
      arrays: the inputs.
      expected: the module they should dispatch to.
    """
    assert xnp_for(*arrays) is expected


def test_tracers_dispatch_to_jax() -> None:
    """Inside jit the arguments are tracers, which are jax arrays."""
    assert jax.jit(lambda x: xnp_for(x).zeros(2))(np.zeros(2)).shape == (2,)


@pytest.mark.parametrize("value", NON_ARRAYS, ids=lambda v: type(v).__name__)
def test_non_arrays_raise(value: object) -> None:
    """A non-array alone is rejected, not treated as numpy.

    Args:
      value: a python value that is not an array.
    """
    with pytest.raises(TypeError, match="Cannot infer the numpy module"):
        xnp_for(value)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", NON_ARRAYS, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("first", [np.zeros(2), jnp.zeros(2)], ids=["numpy", "jax"])
def test_non_arrays_raise_after_an_array(
    first: np.ndarray | jax.Array, value: object
) -> None:
    """Every argument is checked, even once a jax array has decided the module.

    Args:
      first: a valid array ahead of the bad value.
      value: a python value that is not an array.
    """
    with pytest.raises(TypeError, match="Cannot infer the numpy module"):
        xnp_for(first, value)  # ty: ignore[invalid-argument-type]
