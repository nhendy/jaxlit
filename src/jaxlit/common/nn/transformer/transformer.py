"""Transformers as configuration.

    TransformerConfig = input encodings + one layer recipe, `n_layers` times
      LayerConfig     = an ordered list of sublayers
        Sublayer      = SelfAttention | CrossAttention | FeedForward

Architectures are lists of sublayers::

    ff         = FeedForward(mlp=MLPConfig(hidden=(512,), ...))
    encoder    = (SelfAttention(config=a), ff)
    decoder    = (SelfAttention(config=causal), CrossAttention(config=a), ff)
    factorized = (SelfAttention(over=Grid.ROW, config=a),
                  SelfAttention(over=Grid.COLUMN, config=b), ff)

`Grid` is an enum of yours, naming the dims of your tokens: `axes=(Grid.ROW,
Grid.COLUMN)` says the last two dims before the features are rows and columns.
Any number of dims before those are batch.

An encoder-decoder is two transformers: the encoder's output is the decoder's
`context`. To add a kind of sublayer, pattern, encoding or embedding, write a
config implementing that union's Protocol and add it to the union.
"""

import dataclasses
import enum
from typing import Protocol

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
from attrs import validators as v
from jax.typing import DTypeLike

from jaxlit.common.converters import as_tuple
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.common.nn.transformer.attention import AttentionConfig
from jaxlit.common.nn.transformer.encodings import AdditiveEncoding
from jaxlit.common.nn.transformer.feature import Feature
from jaxlit.common.nn.transformer.kernel import AttentionKernel
from jaxlit.common.nn.transformer.tokens import (
    LocatedToken,
    TokenAxis,
    from_sequence,
    to_sequence,
)
from jaxlit.common.shapes import batched


@enum.unique
class Norm(enum.Enum):
    """Normalization of the features going into a sublayer."""

    LAYER = nn.LayerNorm
    RMS = nn.RMSNorm


@attrs.frozen(kw_only=True)
class Build:
    """What every sublayer needs to know about the transformer it is in."""

    # Features per token.
    d_model: int
    # Names of the trailing token dims, in order.
    axes: tuple[enum.Enum, ...]
    # Normalization before every sublayer.
    norm: Norm
    # Compute dtype; params stay float32.
    dtype: DTypeLike = jnp.float32
    # Which implementation solves attention.
    kernel: AttentionKernel = AttentionKernel.XLA


class SublayerConfig(Protocol):
    """The common API of every `Sublayer` member."""

    def make(self, build: Build) -> nn.Module:
        """Build the sublayer.

        Args:
          build: the transformer's d_model, axes, dtype and kernel.

        Returns:
          A module `(tokens, context, *, train) -> (d_model)` update. The tokens come
          normalized; the layer adds the update to the features.
        """
        ...


@attrs.frozen(kw_only=True)
class SelfAttention:
    """Tokens look at each other, along some axes of the token grid.

    The other axes are batch: `over=Grid.STEP` on an `(agent, step)` grid runs one
    attention per agent over its own steps. The same result as masking
    joint attention, at a fraction of the pairs.
    """

    # Heads, patterns and encodings.
    config: AttentionConfig
    # The axis or axes attended over. None: all of them.
    over: tuple[enum.Enum, ...] | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(as_tuple),
        validator=v.optional(v.min_len(1)),
    )

    def make(self, build: Build) -> "SelfAttentionSublayer":
        """Build the sublayer.

        Args:
          build: the transformer's d_model, axes, dtype and kernel.

        Returns:
          The module.
        """
        return SelfAttentionSublayer(config=self, build=build)


class SelfAttentionSublayer(nn.Module):
    """The module `SelfAttention` describes."""

    # The attention, and the axes it runs over.
    config: SelfAttention
    # The surrounding transformer.
    build: Build

    @nn.compact
    @batched.check("..., $, ... -> d_model")
    def __call__(
        self, tokens: LocatedToken, context: LocatedToken | None, *, train: bool
    ) -> jax.Array:
        """Attend among the tokens.

        Args:
          tokens: the normalized tokens.
          context: unused.
          train: forwarded to what differs in training.

        Returns:
          `(d_model)` updates, one per token.
        """
        del context
        b = self.build
        shape = tokens.valid.shape
        first = len(shape) - len(b.axes)
        over = b.axes if self.config.over is None else self.config.over
        dims = tuple(first + b.axes.index(axis) for axis in over)
        grouped = to_sequence(tokens, dims)
        out = self.config.config.make(b.d_model, dtype=b.dtype, kernel=b.kernel)(
            grouped, grouped, train=train
        )
        return from_sequence(out, dims, shape=shape)


@attrs.frozen(kw_only=True)
class CrossAttention:
    """Every token looks at all the context's tokens.

    The context must share the tokens' batch dims; its own token dims may be
    anything.
    """

    # Heads, patterns and encodings.
    config: AttentionConfig

    def make(self, build: Build) -> "CrossAttentionSublayer":
        """Build the sublayer.

        Args:
          build: the transformer's d_model, axes, dtype and kernel.

        Returns:
          The module.
        """
        return CrossAttentionSublayer(config=self, build=build)


class CrossAttentionSublayer(nn.Module):
    """The module `CrossAttention` describes. Normalizes the context itself."""

    # The attention.
    config: CrossAttention
    # The surrounding transformer.
    build: Build

    @nn.compact
    @batched.check("..., $, ... -> d_model")
    def __call__(
        self, tokens: LocatedToken, context: LocatedToken | None, *, train: bool
    ) -> jax.Array:
        """Attend from the tokens to the context.

        Args:
          tokens: the normalized tokens.
          context: what to look at, of any feature width.
          train: forwarded to what differs in training.

        Returns:
          `(d_model)` updates, one per token.

        Raises:
          ValueError: if there is no context, or its batch dims differ.
        """
        if context is None:
            raise ValueError("CrossAttention needs a context, got None")
        b = self.build
        shape, other = tokens.valid.shape, context.valid.shape
        batch = len(shape) - len(b.axes)
        if other[:batch] != shape[:batch] or len(other) <= batch:
            raise ValueError(
                f"context tokens {other} must start with the batch dims "
                f"{shape[:batch]} and have at least one token dim"
            )
        dims = tuple(range(batch, len(shape)))
        context = dataclasses.replace(
            context,
            feature=b.norm.value(dtype=b.dtype, name="context_norm")(context.feature),
        )
        out = self.config.config.make(b.d_model, dtype=b.dtype, kernel=b.kernel)(
            to_sequence(tokens, dims),
            to_sequence(context, tuple(range(batch, len(other)))),
            train=train,
        )
        return from_sequence(out, dims, shape=shape)


@attrs.frozen(kw_only=True)
class FeedForward:
    """An MLP on each token alone."""

    # Typically one hidden layer, 4x as wide as the transformer, with `norm="none"`: the layer normalizes already.
    mlp: MLPConfig

    def make(self, build: Build) -> "FeedForwardSublayer":
        """Build the sublayer.

        Args:
          build: the transformer's d_model, axes, dtype and kernel.

        Returns:
          The module.
        """
        return FeedForwardSublayer(config=self, build=build)


class FeedForwardSublayer(nn.Module):
    """The module `FeedForward` describes.

    Its weights are labelled with `Feature`s, so logical sharding rules can split
    it across devices.
    """

    # The MLP.
    config: FeedForward
    # The surrounding transformer.
    build: Build

    @nn.compact
    @batched.check("..., $, ... -> d_model")
    def __call__(
        self, tokens: LocatedToken, context: LocatedToken | None, *, train: bool
    ) -> jax.Array:
        """Transform each token.

        Args:
          tokens: the normalized tokens.
          context: unused.
          train: forwarded to what differs in training.

        Returns:
          `(d_model)` updates, one per token.
        """
        del context
        b = self.build
        hidden = (Feature.HIDDEN,) * len(self.config.mlp.hidden)
        labels = (Feature.EMBED, *hidden, Feature.EMBED)
        return self.config.mlp.make(b.d_model, dtype=b.dtype, logical_axes=labels)(
            tokens.feature, train=train
        )


type Sublayer = SelfAttention | CrossAttention | FeedForward


@attrs.frozen(kw_only=True)
class LayerConfig:
    """One layer: sublayers in order, each pre-normed with a residual."""

    # What the layer does, first to last.
    sublayers: tuple[Sublayer, ...] = attrs.field(
        converter=as_tuple, validator=v.min_len(1)
    )


class Layer(nn.Module):
    """`x = x + sublayer(norm(x))`, for each sublayer."""

    # The sublayers.
    config: LayerConfig
    # The surrounding transformer.
    build: Build

    @nn.compact
    @batched.check("..., $, ... -> $")
    def __call__(
        self, tokens: LocatedToken, context: LocatedToken | None, *, train: bool
    ) -> LocatedToken:
        """Apply the sublayers.

        Args:
          tokens: the tokens.
          context: what `CrossAttention` looks at.
          train: forwarded to the sublayers.

        Returns:
          The tokens with updated features.
        """
        for i, sublayer in enumerate(self.config.sublayers):
            norm = self.build.norm.value(dtype=self.build.dtype, name=f"norm_{i}")
            normed = dataclasses.replace(tokens, feature=norm(tokens.feature))
            update = sublayer.make(self.build)(normed, context, train=train)
            tokens = dataclasses.replace(tokens, feature=tokens.feature + update)
        return tokens


@attrs.frozen(kw_only=True)
class TransformerConfig:
    """A pre-norm transformer over `LocatedToken`s."""

    # Features per token, in and out.
    d_model: int = attrs.field(validator=v.gt(0))
    # How many times the layer is stacked, each with its own weights.
    n_layers: int = attrs.field(validator=v.gt(0))
    # The recipe every layer follows.
    layer: LayerConfig
    # Names of the trailing token dims, in order, from any enum. However many dims
    # come before them are batch.
    axes: tuple[enum.Enum, ...] = attrs.field(
        default=(TokenAxis.TOKEN,), converter=as_tuple, validator=v.min_len(1)
    )
    # Added to the features before the first layer.
    encodings: tuple[AdditiveEncoding, ...] = attrs.field(
        default=(), converter=as_tuple
    )
    # Before every sublayer, on the context, and on the output.
    norm: Norm = Norm.LAYER

    def __attrs_post_init__(self) -> None:
        """Check that the parts fit together.

        Raises:
          ValueError: if an axis repeats, or a sublayer attends over an axis these
            tokens do not have.
        """
        if len(set(self.axes)) != len(self.axes):
            raise ValueError(f"axes must be distinct, got {self.axes}")
        for sublayer in self.layer.sublayers:
            over = sublayer.over if isinstance(sublayer, SelfAttention) else None
            unknown = set(over or ()) - set(self.axes)
            if unknown:
                raise ValueError(f"over={unknown} not among the axes {self.axes}")

    def make(
        self,
        *,
        dtype: DTypeLike = jnp.float32,
        kernel: AttentionKernel = AttentionKernel.XLA,
    ) -> "Transformer":
        """Build the transformer this config describes.

        Args:
          dtype: compute dtype; params stay float32.
          kernel: which implementation solves attention.

        Returns:
          The module.
        """
        return Transformer(config=self, dtype=dtype, kernel=kernel)


class Transformer(nn.Module):
    """The module `TransformerConfig` describes."""

    # The architecture.
    config: TransformerConfig
    # Compute dtype; params stay float32.
    dtype: DTypeLike = jnp.float32
    # Which implementation solves attention.
    kernel: AttentionKernel = AttentionKernel.XLA

    @nn.compact
    @batched.check("..., $, ... -> $")
    def __call__(
        self,
        tokens: LocatedToken,
        context: LocatedToken | None = None,
        *,
        train: bool,
    ) -> LocatedToken:
        """Run the transformer.

        Args:
          tokens: `(*batch, *axes)` tokens, `d_model` features each.
          context: what `CrossAttention` looks at; same batch dims.
          train: forwarded to layers that differ in training.

        Returns:
          The tokens with new, normalized features; positions and validity are
          the input's.

        Raises:
          ValueError: if the tokens' shape does not match the config, or their
            positions lack something the config reads.
        """
        cfg = self.config
        if tokens.feature.shape[-1] != cfg.d_model:
            raise ValueError(
                f"token features are {tokens.feature.shape[-1]} wide, the "
                f"transformer {cfg.d_model}"
            )
        if tokens.valid.ndim < len(cfg.axes):
            raise ValueError(
                f"tokens of shape {tokens.valid.shape} cannot have axes "
                f"{[a.name for a in cfg.axes]}"
            )
        x = tokens.feature.astype(self.dtype)
        for encoding in cfg.encodings:
            x = x + encoding.make(cfg.d_model, self.dtype)(tokens.position, train=train)
        tokens = dataclasses.replace(tokens, feature=x)
        build = Build(
            d_model=cfg.d_model,
            axes=cfg.axes,
            norm=cfg.norm,
            dtype=self.dtype,
            kernel=self.kernel,
        )
        for i in range(cfg.n_layers):
            tokens = Layer(config=cfg.layer, build=build, name=f"layer_{i}")(
                tokens, context, train=train
            )
        norm = cfg.norm.value(dtype=self.dtype, name="final_norm")
        return dataclasses.replace(tokens, feature=norm(tokens.feature))
