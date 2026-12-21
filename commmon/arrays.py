"""Array shaping and masking helpers, shape-checked with eincheck.

The ragged-to-static operations every JAX preprocessing pipeline needs, in one
place so the padding and masking conventions cannot drift between call sites.

Like `commmon.geometry`, these are numpy/jax agnostic -- the module is resolved
per call via `etils.enp.lazy.get_xnp`, so they work unchanged inside `jax.jit`.
No input is ever passed through `np.asarray` (it would concretize a tracer) and
no branch tests a *value*; the shape branches below are static under trace.
"""

from typing import Any, cast

import eincheck
import jax
import jaxtyping as jt
import numpy as np
from numpy import typing as npt

from commmon import batched
from commmon.array_module import xnp_for


@eincheck.check_func("_ *rest, -> _ *rest")
def pad_to(array: jt.ArrayLike, size: int) -> jt.ArrayLike:
    """Zero-pad (or truncate) the leading axis to exactly `size`.

    The trailing shape is preserved, which is what makes this safe to apply to
    `(a, t, 2)` trajectories and `(a,)` labels alike. Both branches below test
    `array.shape`, which jax knows statically, so this traces.

    Args:
      array: `(n_rows, *rest)` array, numpy or jax.
      size: the leading size wanted.

    Returns:
      `(size, *rest)`: `array` itself if already that size, its first `size`
      rows if longer, else zero-padded at the end.

    Raises:
      ValueError: if `size < 0`.
    """
    if size < 0:
        raise ValueError(f"size must be >= 0, got {size}")

    if array.shape[0] == size:
        return array
    if array.shape[0] > size:
        return array[:size]

    xnp = xnp_for(array)
    widths = [(0, size - array.shape[0])] + [(0, 0)] * (array.ndim - 1)
    return xnp.pad(array, widths)


@eincheck.check_func("*batch, *batch -> *batch")
def zero_invalid(array: jt.ArrayLike, valid: jt.ArrayLike) -> jt.ArrayLike:
    """Zero every entry where `valid` is False, preserving dtype.

    Invalid entries are masked everywhere downstream, so their contents are
    arbitrary -- but leaving stale values in them means a bug that ignores the
    mask produces plausible numbers instead of obviously wrong ones. Zeroing
    makes that failure loud.

    For trailing feature axes (e.g. `(a, t)` validity over `(a, t, 2)` points)
    use `zero_invalid_points`, which broadcasts the mask for you.

    Args:
      array: `(*batch)` values.
      valid: `(*batch)` bool mask.

    Returns:
      `(*batch)` `array` with invalid entries zeroed, same dtype.
    """
    xnp = xnp_for(array, valid)
    return xnp.where(valid, array, xnp.zeros((), dtype=array.dtype))


@eincheck.check_func("*batch n_features, *batch -> *batch n_features")
def zero_invalid_points(array: jt.ArrayLike, valid: jt.ArrayLike) -> jt.ArrayLike:
    """`zero_invalid` for arrays with one trailing feature axis.

    The mask is per-point; the feature axis is zeroed as a unit, so a masked
    point never ends up half-written.

    Args:
      array: `(*batch, n_features)` points.
      valid: `(*batch)` bool mask, one per point.

    Returns:
      `(*batch, n_features)` `array` with invalid points zeroed, same dtype.
    """
    xnp = xnp_for(array, valid)
    return xnp.where(valid[..., None], array, xnp.zeros((), dtype=array.dtype))


@eincheck.check_func("-> _")
def prefix_mask(num_true: int, size: int, *, xnp=np) -> jt.ArrayLike:
    """Boolean mask with the first `num_true` entries set.

    The companion to `pad_to`: padding appends at the end, so a valid-row mask is
    always a prefix. Built by comparison rather than slice assignment, which jax
    arrays do not support.

    Args:
      num_true: how many leading entries are True.
      size: mask length.
      xnp: the array module to build it with, `np` or `jnp`.

    Returns:
      `(size,)` bool mask.

    Raises:
      ValueError: if `num_true` is outside `[0, size]`.
    """
    if not 0 <= num_true <= size:
        raise ValueError(f"num_true {num_true} outside [0, {size}]")
    return xnp.arange(size) < num_true


@batched.check("n_values, n_values, -> n_smallest")
def smallest_k[ArrayT: jax.Array | npt.NDArray[Any]](
    values: ArrayT, allowed: ArrayT, k: int
) -> ArrayT:
    """Where the `k` smallest allowed values are, e.g. the nearest neighbours.

    Args:
      values: `(*batch, n_values)` values, e.g. distances.
      allowed: `(*batch, n_values)` bool; the others come last, so mask what you gather.
      k: how many; capped at `n_values`.

    Returns:
      `(*batch, min(k, n_values))` indices into the values, smallest first.
    """
    xnp = xnp_for(values, allowed)
    masked = xnp.where(allowed, values, xnp.inf)
    k = min(k, masked.shape[-1])
    if xnp is np:
        index = np.argsort(masked, axis=-1, kind="stable")[..., :k]
    else:
        index = jax.lax.top_k(-masked, k)[1]
    return cast(ArrayT, index)


def take_rows[ArrayT: jax.Array | npt.NDArray[Any]](
    array: ArrayT, index: ArrayT
) -> ArrayT:
    """Pick rows of `array`, different ones for each query.

    Args:
      array: `(*batch, n_rows, *rest)` the rows.
      index: `(*batch, n_queries, n_picked)` the rows each query wants.

    Returns:
      `(*batch, n_queries, n_picked, *rest)` the rows.
    """
    n = index.ndim - 2
    eincheck.check_shapes(
        array=(array, "*batch n_rows *rest"),
        index=(index, "*batch n_queries n_picked"),
        batch=index.shape[:n],
    )
    rest = (1,) * (array.ndim - n - 1)
    xnp = xnp_for(array, index)
    picked = cast(Any, xnp).take_along_axis(
        xnp.expand_dims(array, n), index.reshape(*index.shape, *rest), axis=n + 1
    )
    return cast(ArrayT, picked)
