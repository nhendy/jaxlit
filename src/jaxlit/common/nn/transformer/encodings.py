"""Position encodings added to the features at a transformer's input."""

from typing import Protocol

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
from attrs import validators as v
from jax.typing import DTypeLike

from jaxlit.common.converters import as_tuple
from jaxlit.common.geometry import unit_vector
from jaxlit.common.nn.embedding import Embedding
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.common.nn.transformer.tokens import Coordinate, Position
from jaxlit.common.shapes import batched


class AdditiveEncodingConfig(Protocol):
    """The common API of every `AdditiveEncoding` member."""

    def make(self, d_model: int, dtype: DTypeLike) -> nn.Module:
        """Build the encoding.

        Args:
          d_model: output features.
          dtype: compute dtype.

        Returns:
          A module `(position, *, train) -> (d_model)`.
        """
        ...


@attrs.frozen(kw_only=True)
class Encode:
    """Embed some coordinates, then project them to the transformer's d_model.

    The embedding decides the kind of encoding: `Identity` is a linear one,
    `SinCos` a sinusoidal one, `OneHot` a learned table. HEADING is embedded as
    its cosine and sine, so there is no jump at +-pi.

    Absolute: the result depends on the frame the positions are in.
    """

    # What to read; one coordinate or several.
    on: tuple[Coordinate, ...] = attrs.field(converter=as_tuple, validator=v.min_len(1))
    # Applied to each coordinate separately; the results are concatenated.
    embedding: Embedding
    # Projects to the transformer's d_model. None: one linear map without bias.
    mlp: MLPConfig | None = None

    def make(self, d_model: int, dtype: DTypeLike) -> "CoordinateEncoder":
        """Build the encoding.

        Args:
          d_model: output features.
          dtype: compute dtype.

        Returns:
          The module.
        """
        return CoordinateEncoder(config=self, d_model=d_model, dtype=dtype)


class CoordinateEncoder(nn.Module):
    """The module `Encode` describes."""

    # What to embed, and how.
    config: Encode
    # Output features, the transformer's d_model.
    d_model: int
    # Compute dtype of the projection; the embedding runs in float32.
    dtype: DTypeLike = jnp.float32

    @nn.compact
    @batched.check("..., $ -> _")
    def __call__(self, position: Position, *, train: bool) -> jax.Array:
        """Encode positions.

        Args:
          position: where the tokens are.
          train: forwarded to the MLP.

        Returns:
          `(d_model)` encodings, one per token.

        Raises:
          ValueError: if `position` lacks a coordinate the config names.
        """
        columns: list[jax.Array] = []
        for which in self.config.on:
            value = position.coordinate(which)
            if which is Coordinate.HEADING:
                columns += jnp.unstack(unit_vector(value), axis=-1)
            else:
                columns.append(value)
        x = jnp.concatenate([self.config.embedding(c) for c in columns], axis=-1)
        if self.config.mlp is None:
            return nn.Dense(self.d_model, use_bias=False, dtype=self.dtype)(x)
        return self.config.mlp.make(self.d_model, dtype=self.dtype)(x, train=train)


# What `TransformerConfig.encodings` holds.
type AdditiveEncoding = Encode
