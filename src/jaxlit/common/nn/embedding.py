"""Parameter-free embeddings: an array in, the same array plus a feature axis out.

Every embedding maps `(*n)` to `(*n, embed_dim)`, is numpy/jax agnostic, and runs
under `jax.jit`. Each one is a frozen attrs class, so it is its own config: put
the `Embedding` union in a config field and call the value directly.

Outputs are floating: a floating input keeps its dtype, anything else becomes
float32.
"""

import abc
from typing import Any, cast

import attrs
import eincheck
import jax
import jax.numpy as jnp
import numpy as np
from attrs import validators as v
from numpy import typing as npt

from jaxlit.common.shapes.array_module import xnp_for

type _Array = jax.Array | npt.NDArray[Any]


def _float_dtype(x: _Array) -> np.dtype:
    """The dtype an embedding of `x` comes out in.

    Args:
      x: `(*n)` input of any dtype.

    Returns:
      `x.dtype` if floating (bfloat16 included), else float32.
    """
    return x.dtype if jnp.issubdtype(x.dtype, jnp.floating) else np.dtype(np.float32)


class EmbeddingBase(abc.ABC):
    """An elementwise embedding. Subclasses implement `embed_dim` and `_call`."""

    def __call__[ArrayT: jax.Array | npt.NDArray[Any]](self, x: ArrayT) -> ArrayT:
        """Embed every element of `x`.

        Args:
          x: `(*n)` values, numpy or jax.

        Returns:
          `(*n, embed_dim)` embeddings, from the same array module as `x`.
        """
        out = self._call(x)
        eincheck.check_shapes(
            (x, "*batch"), (out, "*batch embed_dim"), embed_dim=self.embed_dim
        )
        # `_call` stays in the input's array module, which the stubs cannot express.
        return cast(ArrayT, out)

    @property
    @abc.abstractmethod
    def embed_dim(self) -> int:
        """Size of the trailing axis this embedding adds.

        Returns:
          The embedding dimension.
        """

    @abc.abstractmethod
    def _call(self, x: _Array) -> _Array:
        """The embedding itself; `__call__` checks its shapes.

        Args:
          x: `(*n)` values, numpy or jax.

        Returns:
          `(*n, embed_dim)` embeddings.
        """


def _sines_and_cosines(x: _Array, angular: npt.NDArray[np.float64]) -> _Array:
    """Sine and cosine of `x` at several frequencies.

    Args:
      x: `(*n)` values, numpy or jax.
      angular: `(f,)` frequencies, radians per unit of `x`.

    Returns:
      `(*n, 2 * f)`: all the sines, then all the cosines.
    """
    xnp = xnp_for(x)
    dtype = _float_dtype(x)
    # Half-precision phases would be useless: compute in float32 or wider.
    wide = jnp.promote_types(dtype, jnp.float32)
    phase = x[..., None].astype(wide) * xnp.asarray(angular, dtype=wide)
    return xnp.concatenate([xnp.sin(phase), xnp.cos(phase)], axis=-1).astype(dtype)


def _above_min_scale(
    instance: "SinCos", attribute: "attrs.Attribute[float]", value: float
) -> None:
    """attrs validator: `max_scale` must exceed `min_scale`.

    Args:
      instance: the `SinCos` being built; supplies `min_scale`.
      attribute: the field being validated; unused.
      value: the proposed `max_scale`.

    Raises:
      ValueError: if `value <= instance.min_scale`.
    """
    if value <= instance.min_scale:
        raise ValueError(
            f"max_scale={value} must exceed min_scale={instance.min_scale}"
        )


@attrs.frozen(kw_only=True)
class SinCos(EmbeddingBase):
    """Sines and cosines at log-spaced wavelengths.

    Both scales are differences between two inputs, in the units of `x`:

    * `min_scale`: the smallest difference that must be easy to see. Inputs this
      far apart land on opposite sides of the finest sin/cos circle. Smaller
      differences still register, but shrink in proportion.
    * `max_scale`: the largest difference that must stay unambiguous. Up to here,
      the coarsest circle keeps moving inputs further apart; beyond, it wraps
      around and far-apart inputs start to look close again.

    A scale is half a wavelength: opposite sides of a circle are half a turn apart.

    Example: positions in [-100, 100] m, resolved to 0.5 m, span 200 m, so
    `SinCos(min_scale=0.5, max_scale=200.0, num_frequencies=16)`.

    The finest phase is `pi * x / min_scale`, so float32 inputs blur once
    `|x| / min_scale` nears 1e6; center large coordinates first.
    """

    # Smallest difference in `x` to resolve: half the shortest wavelength.
    min_scale: float = attrs.field(validator=v.gt(0.0))
    # Largest difference in `x` to keep unambiguous: half the longest wavelength.
    # For x in [lo, hi] that is `hi - lo`, not `max(abs(x))`.
    max_scale: float = attrs.field(validator=[v.lt(float("inf")), _above_min_scale])
    # Wavelengths, log-spaced from shortest to longest; two features each.
    num_frequencies: int = attrs.field(validator=v.ge(2))

    @property
    def embed_dim(self) -> int:
        """A sine and a cosine per frequency.

        Returns:
          `2 * num_frequencies`.
        """
        return 2 * self.num_frequencies

    @property
    def wavelengths(self) -> npt.NDArray[np.float64]:
        """The period of each sin/cos pair, in the units of `x`.

        Returns:
          `(num_frequencies,)` from `2 * min_scale` up to `2 * max_scale`.
        """
        return 2.0 * np.geomspace(self.min_scale, self.max_scale, self.num_frequencies)

    def _call(self, x: _Array) -> _Array:
        """All the sines, then all the cosines, each from finest to coarsest.

        Args:
          x: `(*n)` values, numpy or jax.

        Returns:
          `(*n, 2 * num_frequencies)` features in [-1, 1].
        """
        return _sines_and_cosines(x, 2.0 * np.pi / self.wavelengths)


@attrs.frozen(kw_only=True)
class Harmonics(EmbeddingBase):
    """Sines and cosines of 1, 2, ... times an angle, for headings and bearings.

    Whole frequencies make a full turn no change at all, so there is no jump
    between -pi and pi. Higher ones tell smaller angles apart.
    """

    # Frequencies, 1 up to this; two features each.
    num_frequencies: int = attrs.field(validator=v.gt(0))

    @property
    def embed_dim(self) -> int:
        """A sine and a cosine per frequency.

        Returns:
          `2 * num_frequencies`.
        """
        return 2 * self.num_frequencies

    @property
    def wavelengths(self) -> npt.NDArray[np.float64]:
        """The period of each sin/cos pair, in radians.

        Returns:
          `(num_frequencies,)`: a full turn, a half, a third, ...
        """
        return 2.0 * np.pi / np.arange(1, self.num_frequencies + 1)

    def _call(self, x: _Array) -> _Array:
        """All the sines, then all the cosines, each from coarsest to finest.

        Args:
          x: `(*n)` angles in radians, numpy or jax.

        Returns:
          `(*n, 2 * num_frequencies)` features in [-1, 1].
        """
        return _sines_and_cosines(x, 2.0 * np.pi / self.wavelengths)


@attrs.frozen(kw_only=True)
class OneHot(EmbeddingBase):
    """One-hot encoding of integer classes; an out-of-range class is all zeros."""

    # Number of classes; valid inputs are 0 to `num_classes - 1`.
    num_classes: int = attrs.field(validator=v.gt(0))

    @property
    def embed_dim(self) -> int:
        """One feature per class.

        Returns:
          `num_classes`.
        """
        return self.num_classes

    def _call(self, x: _Array) -> _Array:
        """1 at each element's class, 0 elsewhere.

        Args:
          x: `(*n)` integer classes, numpy or jax.

        Returns:
          `(*n, num_classes)` float32 one-hot vectors.

        Raises:
          TypeError: if `x` is not an integer array.
        """
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise TypeError(f"OneHot needs integer classes, got {x.dtype}")
        classes = xnp_for(x).arange(self.num_classes)
        return (x[..., None] == classes).astype(np.float32)


@attrs.frozen(kw_only=True)
class Identity(EmbeddingBase):
    """The value itself, as a single feature."""

    @property
    def embed_dim(self) -> int:
        """The value is the only feature.

        Returns:
          1.
        """
        return 1

    def _call(self, x: _Array) -> _Array:
        """Add a trailing axis.

        Args:
          x: `(*n)` values, numpy or jax.

        Returns:
          `(*n, 1)` the same values, floating.
        """
        return x[..., None].astype(_float_dtype(x))


@attrs.frozen(kw_only=True)
class Log1p(EmbeddingBase):
    """`log(1 + x / scale)`, mirrored for negative `x`, as a single feature.

    Compresses heavy-tailed values such as distances and speeds: roughly linear
    below `scale`, logarithmic above it. Finite everywhere, zero at zero.
    """

    # Where linear turns logarithmic, in the units of `x`.
    scale: float = attrs.field(default=1.0, validator=v.gt(0.0))

    @property
    def embed_dim(self) -> int:
        """The compressed value is the only feature.

        Returns:
          1.
        """
        return 1

    def _call(self, x: _Array) -> _Array:
        """Compress the magnitude, keep the sign.

        Args:
          x: `(*n)` values, numpy or jax.

        Returns:
          `(*n, 1)` compressed values.
        """
        xnp = xnp_for(x)
        dtype = _float_dtype(x)
        x = x[..., None].astype(dtype)
        # Not `sign(x) * log1p(abs(x))`: jax would give that zero gradient at 0.
        sign = xnp.where(x < 0, -1, 1).astype(dtype)
        return sign * xnp.log1p(sign * x / self.scale)


# What a config field holds: `embedding: Embedding = SinCos(...)`.
type Embedding = SinCos | Harmonics | OneHot | Identity | Log1p

# The embeddings made of `num_frequencies` sines, then as many cosines.
type Sinusoid = SinCos | Harmonics
