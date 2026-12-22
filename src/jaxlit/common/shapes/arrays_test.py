"""Tests for the ragged-to-static array helpers.

Covers numpy and jax alike, plus tracing, because these run both in Grain
workers (numpy) and potentially inside a jitted step (tracers).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.common.shapes.arrays import (
    pad_to,
    prefix_mask,
    smallest_k,
    take_rows,
    zero_invalid,
    zero_invalid_points,
)
from jaxlit.testing.fixtures import parameterized_fixture


@parameterized_fixture
def shape() -> dict[str, tuple[int, ...]]:
    """Trailing shapes `pad_to` must preserve untouched.

    Returns:
      Shapes by name; the fixture yields one per test.
    """
    return {
        "scalar_rows": (5,),
        "vector_rows": (5, 2),
        "trajectories": (5, 11, 2),
    }


# --- pad_to -------------------------------------------------------------------


def test_pad_to_grows_the_leading_axis(shape: tuple[int, ...]) -> None:
    """Padding grows only the leading axis.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    out = pad_to(np.ones(shape), 9)
    assert out.shape == (9, *shape[1:])


def test_pad_to_truncates_when_over_budget(shape: tuple[int, ...]) -> None:
    """Truncation shrinks only the leading axis.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    out = pad_to(np.ones(shape), 3)
    assert out.shape == (3, *shape[1:])


def test_pad_to_is_a_noop_at_exact_size(shape: tuple[int, ...]) -> None:
    """At the exact size the input comes back unchanged.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    array = np.ones(shape)
    assert pad_to(array, shape[0]) is array


def test_pad_to_fills_with_zeros(shape: tuple[int, ...]) -> None:
    """Original rows are kept and padding rows are zero.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    out = np.asarray(pad_to(np.ones(shape), 9))
    assert out[: shape[0]].all()
    assert not out[shape[0] :].any()


def test_pad_to_preserves_dtype() -> None:
    """float, int and bool inputs keep their dtype."""
    for dtype in (np.float32, np.int32, bool):
        assert np.asarray(pad_to(np.ones((2,), dtype=dtype), 4)).dtype == dtype


def test_pad_to_rejects_negative_size() -> None:
    """A negative size is an error."""
    with pytest.raises(ValueError, match="size"):
        pad_to(np.ones((2, 2)), -1)


def test_pad_to_works_on_jax_arrays(shape: tuple[int, ...]) -> None:
    """jax inputs give jax outputs.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    out = pad_to(jnp.ones(shape), 9)
    assert isinstance(out, jax.Array)
    assert out.shape == (9, *shape[1:])


def test_pad_to_traces(shape: tuple[int, ...]) -> None:
    """The shape branches must be static, not value-dependent.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    out = jax.jit(lambda x: pad_to(x, 9))(jnp.ones(shape))
    assert out.shape == (9, *shape[1:])


# --- masking ------------------------------------------------------------------


def test_zero_invalid_zeroes_only_masked_entries() -> None:
    """Valid entries are untouched; invalid ones are zero."""
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    valid = np.array([[True, False, True], [False, True, True]])
    out = np.asarray(zero_invalid(array, valid))
    np.testing.assert_array_equal(out[valid], array[valid])
    np.testing.assert_array_equal(out[~valid], 0.0)


def test_zero_invalid_preserves_dtype() -> None:
    """An int input stays int."""
    out = zero_invalid(np.ones((3,), dtype=np.int32), np.ones((3,), bool))
    assert np.asarray(out).dtype == np.int32


def test_zero_invalid_points_zeroes_whole_points() -> None:
    """A masked point must never end up half-written."""
    array = np.ones((2, 3, 2), dtype=np.float32)
    valid = np.array([[True, False, True], [False, True, True]])
    out = np.asarray(zero_invalid_points(array, valid))
    np.testing.assert_array_equal(out[~valid], 0.0)
    assert (out[valid] == 1.0).all()


def test_zero_invalid_points_rejects_mismatched_mask() -> None:
    """A mask of the wrong shape is rejected."""
    with pytest.raises(ValueError):
        zero_invalid_points(np.ones((2, 3, 2)), np.ones((2, 5), bool))


def test_masking_traces() -> None:
    """`zero_invalid_points` works under `jax.jit`."""
    out = jax.jit(zero_invalid_points)(jnp.ones((2, 3, 2)), jnp.ones((2, 3), bool))
    assert out.shape == (2, 3, 2)


# --- prefix_mask --------------------------------------------------------------


def test_prefix_mask_sets_a_prefix() -> None:
    """The first `num_true` entries are True, the rest False."""
    np.testing.assert_array_equal(
        np.asarray(prefix_mask(2, 5)), [True, True, False, False, False]
    )


def test_prefix_mask_endpoints() -> None:
    """0 and `size` give all False and all True."""
    assert not np.asarray(prefix_mask(0, 4)).any()
    assert np.asarray(prefix_mask(4, 4)).all()


def test_prefix_mask_rejects_out_of_range() -> None:
    """`num_true > size` is an error."""
    with pytest.raises(ValueError, match="num_true"):
        prefix_mask(5, 4)


def test_prefix_mask_can_build_jax_arrays() -> None:
    """Built by comparison, not slice assignment -- jax arrays reject the latter."""
    out = prefix_mask(2, 5, xnp=jnp)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(np.asarray(out), [True, True, False, False, False])


def test_prefix_mask_agrees_across_backends() -> None:
    """numpy and jax build the same mask."""
    np.testing.assert_array_equal(
        np.asarray(prefix_mask(3, 7)), np.asarray(prefix_mask(3, 7, xnp=jnp))
    )


# --- pad/mask together --------------------------------------------------------


def test_pad_then_prefix_mask_agree(shape: tuple[int, ...]) -> None:
    """The two are companions: padding appends, so the mask is a prefix.

    Args:
      shape: the input's shape; its trailing dims must survive.
    """
    padded = np.asarray(pad_to(np.ones(shape), 9))
    mask = np.asarray(prefix_mask(shape[0], 9))
    assert padded[mask].all()
    assert not padded[~mask].any()


# --- picking rows -------------------------------------------------------------


@pytest.mark.parametrize("xnp", [np, jnp], ids=["numpy", "jax"])
def test_smallest_k_skips_what_is_not_allowed(xnp) -> None:
    """Smallest first, disallowed last, `k` capped; a shared mask broadcasts.

    Args:
      xnp: the inputs' module.
    """
    values = xnp.asarray([[3.0, 1.0, 2.0, 0.0], [0.0, 5.0, 4.0, 9.0]])
    allowed = xnp.asarray([[True, True, True, False]])
    got = np.asarray(smallest_k(values, allowed, 2))
    np.testing.assert_array_equal(got, [[1, 2], [0, 2]])
    everything = np.asarray(smallest_k(values, allowed, 9))
    np.testing.assert_array_equal(everything, [[1, 2, 0, 3], [0, 2, 1, 3]])


@pytest.mark.parametrize("batch", [(), (2,), (2, 3)], ids=str)
@pytest.mark.parametrize("rest", [(), (4,), (2, 3)], ids=str)
@pytest.mark.parametrize("xnp", [np, jnp], ids=["numpy", "jax"])
def test_take_rows_matches_a_loop(
    xnp, rest: tuple[int, ...], batch: tuple[int, ...]
) -> None:
    """Each query gets its own rows, whatever dims come before and after.

    Args:
      xnp: the inputs' module.
      rest: a row's shape.
      batch: leading dims.
    """
    rng = np.random.default_rng(0)
    array = rng.normal(size=(*batch, 5, *rest)).astype(np.float32)
    index = rng.integers(5, size=(*batch, 3, 2))
    got = np.asarray(take_rows(xnp.asarray(array), xnp.asarray(index)))
    assert got.shape == (*batch, 3, 2, *rest)
    for b in np.ndindex(batch):
        np.testing.assert_array_equal(got[b], array[b][index[b]])


def test_take_rows_rejects_mismatched_batches() -> None:
    """Index and array must agree on the leading dims."""
    with pytest.raises(ValueError):
        take_rows(np.ones((3, 5, 2)), np.zeros((4, 1, 1), int))
