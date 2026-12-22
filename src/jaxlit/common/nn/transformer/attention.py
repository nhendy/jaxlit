"""Attention whose position dependence is configuration.

An `AttentionConfig` answers three questions: how many heads, who may look at
whom (`patterns`, `neighbors`), and how position gets in (`encodings`).

Every step maps an `AttentionProblem` -- queries, keys, values, their positions
and a mask -- to another one with the same shape contract:

1. project queries, keys and values, once per token;
2. mask: valid keys, AND every pattern;
3. `neighbors` keeps each query's closest allowed keys;
4. each encoding rewrites the problem (rotates heads, adds relative terms);
5. `fused_attention` solves it.

Flax's `MultiHeadDotProductAttention` does step 1 and merges the heads after step
5; the steps in between are its `attention_fn`.

Shapes are those of one example; batch dims in front are implied (see
`docs/shape_checks.md`). The names used in specs and docstrings:

* `n_queries`: tokens that look;
* `n_keys`: tokens looked at; a value goes with every key;
* `n_neighbors`: keys a query keeps after `neighbors`;
* `n_heads`: attention heads;
* `head_dim`: channels of one head;
* `d_model`: features of one token;
* `n_queries $`: a data class holding `n_queries` of what it describes, so a
  `Position` whose `pose` is `(n_queries, 3)`.

The queries of a problem share its keys. When they need keys of their own --
their nearest, or keys seen from their frame -- `per_query` and `select_keys`
make each query its own batch element with `n_queries = 1`.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Protocol

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
from attrs import validators as v
from flax import struct
from jax.typing import DTypeLike

from jaxlit.common.converters import as_tuple
from jaxlit.common.geometry import distance_to, relative_pose, rotate
from jaxlit.common.nn.embedding import Embedding, Harmonics, Log1p, Sinusoid
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.common.nn.transformer.kernel import AttentionKernel, fused_attention
from jaxlit.common.nn.transformer.tokens import (
    Coordinate,
    LocatedToken,
    Position,
)
from jaxlit.common.shapes import batched
from jaxlit.common.shapes.arrays import smallest_k


@batched.data(
    query="n_queries n_heads head_dim",
    key="n_keys n_heads head_dim",
    value="n_keys n_heads head_dim",
    query_position="n_queries $",
    key_position="n_keys $",
    mask="n_queries n_keys",
)
@struct.dataclass
class AttentionProblem:
    """Queries and the keys they share."""

    # Projected queries, split into heads.
    query: jax.Array
    # Projected keys, split into heads.
    key: jax.Array
    # Projected values, split into heads.
    value: jax.Array
    # Where the queries are.
    query_position: Position
    # Where the keys are.
    key_position: Position
    # Bool: the query may attend to the key.
    mask: jax.Array


@batched.lift("$ -> ...")
def per_query(problem: AttentionProblem) -> AttentionProblem:
    """One problem per query, each with its own copy of the keys.

    Costs `n_queries * n_keys` memory once a step makes the copies differ.

    Args:
      problem: queries sharing their keys.

    Returns:
      A batch of `n_queries` problems, each with 1 query and all the keys.
    """
    n_queries = problem.mask.shape[0]
    key, value, key_position = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (n_queries, *x.shape)),
        (problem.key, problem.value, problem.key_position),
    )
    return AttentionProblem(
        query=problem.query[:, None],
        key=key,
        value=value,
        query_position=jax.tree.map(lambda x: x[:, None], problem.query_position),
        key_position=key_position,
        mask=problem.mask[:, None],
    )


@batched.lift("$, n_queries n_neighbors -> ...")
def select_keys(problem: AttentionProblem, index: jax.Array) -> AttentionProblem:
    """One problem per query, each with only some of the keys.

    Args:
      problem: queries sharing their keys.
      index: `(n_queries, n_neighbors)` the keys each query keeps.

    Returns:
      A batch of `n_queries` problems, each with 1 query and `n_neighbors` keys.
    """
    key, value, key_position = jax.tree.map(
        lambda x: x[index], (problem.key, problem.value, problem.key_position)
    )
    return AttentionProblem(
        query=problem.query[:, None],
        key=key,
        value=value,
        query_position=jax.tree.map(lambda x: x[:, None], problem.query_position),
        key_position=key_position,
        mask=jnp.take_along_axis(problem.mask, index, axis=-1)[:, None],
    )


# --- patterns: who may look at whom -------------------------------------------


class PatternConfig(Protocol):
    """The common API of every `Pattern` member."""

    def allowed(self, query: Position, key: Position) -> jax.Array:
        """Whether a query may attend to a key. Patterns are ANDed together.

        Write it for one pair; it is called on positions that broadcast to all
        pairs.

        Args:
          query: where the query is.
          key: where the key is.

        Returns:
          Bool, True = may attend.
        """
        ...


@batched.lift("n_queries $, n_keys $ -> n_queries 1 $, 1 n_keys $")
def _all_pairs(query: Position, key: Position) -> tuple[Position, Position]:
    """Shape positions so that they broadcast to every query-key pair.

    Args:
      query: `(n_queries)` where the queries are.
      key: `(n_keys)` where the keys are.

    Returns:
      The same positions, shaped `(n_queries, 1)` and `(1, n_keys)`.
    """
    return (
        jax.tree.map(lambda x: x[:, None], query),
        jax.tree.map(lambda x: x[None], key),
    )


@attrs.frozen(kw_only=True)
class Causal:
    """Attend to the present and past: keys whose coordinate is not larger."""

    # What orders the tokens, usually STEP.
    on: Coordinate

    @batched.check("..., $, $ -> ")
    def allowed(self, query: Position, key: Position) -> jax.Array:
        """Whether the key is at or before the query.

        Args:
          query: where the query is.
          key: where the key is.

        Returns:
          Bool.
        """
        return key.coordinate(self.on) <= query.coordinate(self.on)


@attrs.frozen(kw_only=True)
class Same:
    """Attend within a group: keys with an equal coordinate.

    If the group is an axis of the token grid, `SelfAttention(over=...)` gives
    the same result without computing the pairs this masks out.
    """

    # What names the group, e.g. SEGMENT.
    on: Coordinate

    @batched.check("..., $, $ -> ")
    def allowed(self, query: Position, key: Position) -> jax.Array:
        """Whether the key is in the query's group.

        Args:
          query: where the query is.
          key: where the key is.

        Returns:
          Bool.
        """
        return key.coordinate(self.on) == query.coordinate(self.on)


@attrs.frozen(kw_only=True)
class Different:
    """Attend across groups only: keys with a different coordinate."""

    # What names the group, e.g. SEGMENT.
    on: Coordinate

    @batched.check("..., $, $ -> ")
    def allowed(self, query: Position, key: Position) -> jax.Array:
        """Whether the key is outside the query's group.

        Args:
          query: where the query is.
          key: where the key is.

        Returns:
          Bool.
        """
        return key.coordinate(self.on) != query.coordinate(self.on)


@attrs.frozen(kw_only=True)
class Within:
    """Attend to keys at most `radius` away."""

    # In the units of `Position.pose`.
    radius: float = attrs.field(validator=v.gt(0.0))

    @batched.check("..., $, $ -> ")
    def allowed(self, query: Position, key: Position) -> jax.Array:
        """Whether the key is near the query.

        Args:
          query: where the query is.
          key: where the key is.

        Returns:
          Bool.
        """
        return distance_to(query.xy, key.xy) <= self.radius


type Pattern = Causal | Same | Different | Within


@attrs.frozen(kw_only=True)
class Nearest:
    """Each query keeps its `k` closest allowed keys, itself included if allowed.

    Memory for keys and values goes from `n_keys` to `n_queries * k`, but everything
    pairwise after it, such as `RelativePose`, goes from `n_queries * n_keys` to
    `n_queries * k`.
    """

    # Keys kept per query; all of them if there are fewer.
    k: int = attrs.field(validator=v.gt(0))

    def __call__(self, problem: AttentionProblem) -> AttentionProblem:
        """Drop all but the nearest allowed keys.

        Args:
          problem: the problem, already masked.

        Returns:
          A batch of problems with one query and `min(k, n_keys)` keys each.
        """
        query, key = _all_pairs(problem.query_position, problem.key_position)
        distance = distance_to(query.xy, key.xy)
        return select_keys(problem, smallest_k(distance, problem.mask, self.k))


# --- encodings: how position gets in ------------------------------------------


class AttentionEncodingConfig(Protocol):
    """The common API of every `AttentionEncoding` member."""

    def make(self, dtype: DTypeLike) -> Callable[..., AttentionProblem]:
        """Build the encoding.

        Args:
          dtype: compute dtype.

        Returns:
          `(problem, *, train) -> AttentionProblem`: a flax module, or a function if
          there is nothing to learn. It must not unmask keys.
        """
        ...


@attrs.frozen(kw_only=True)
class RotaryAxis:
    """One coordinate for `Rotary` to encode."""

    # What to read.
    on: Coordinate
    # Its frequencies: one channel pair turns at each.
    embedding: Sinusoid

    def __attrs_post_init__(self) -> None:
        """Check that headings wrap.

        Raises:
          ValueError: if HEADING is given anything but `Harmonics`, which would make
            pi and -pi different headings.
        """
        if self.on is Coordinate.HEADING and not isinstance(self.embedding, Harmonics):
            raise ValueError("HEADING needs Harmonics, or it does not wrap")


@attrs.frozen(kw_only=True)
class Rotary:
    """RoPE: rotate query and key channel pairs by angles set by their positions.

    Attention then depends on coordinate *differences* only: shifting X, Y, STEP
    or HEADING of every token alike changes nothing. Rotating the scene does
    change X and Y differences; only `RelativePose` is invariant to that.

    Each axis turns `num_frequencies` pairs of a head, in order; pairs left over
    are not rotated. Adds no parameters.
    """

    # The coordinates to encode.
    axes: tuple[RotaryAxis, ...] = attrs.field(
        converter=as_tuple, validator=v.min_len(1)
    )

    def make(self, dtype: DTypeLike) -> Callable[..., AttentionProblem]:
        """Build the encoding.

        Args:
          dtype: unused; angles are float32 and heads keep their dtype.

        Returns:
          `rotate_queries_and_keys` over these axes.
        """
        del dtype
        return functools.partial(rotate_queries_and_keys, axes=self.axes)


@batched.check("$ -> $")
def rotate_queries_and_keys(
    problem: AttentionProblem, *, axes: tuple[RotaryAxis, ...], train: bool
) -> AttentionProblem:
    """Apply RoPE to both sides of a problem.

    Args:
      problem: the attention problem.
      axes: the coordinates to encode.
      train: unused; the same in training.

    Returns:
      The problem with rotated queries and keys.
    """
    del train
    return dataclasses.replace(
        problem,
        query=rotate_heads(problem.query, problem.query_position, axes=axes),
        key=rotate_heads(problem.key, problem.key_position, axes=axes),
    )


@batched.check("n_heads head_dim, $ -> n_heads head_dim")
def rotate_heads(
    x: jax.Array, position: Position, *, axes: tuple[RotaryAxis, ...]
) -> jax.Array:
    """Turn channel pairs `(i, i + pairs)` by angles set by a token's position.

    Args:
      x: `(n_heads, head_dim)` one token's heads.
      position: where it is.
      axes: the coordinates to encode.

    Returns:
      `(n_heads, head_dim)` rotated heads, same dtype.
    """
    # From positions, so float32 even when the heads are bf16.
    angle = jnp.concatenate(
        [
            2 * jnp.pi * position.coordinate(a.on)[..., None] / a.embedding.wavelengths
            for a in axes
        ],
        axis=-1,
    )
    pairs = angle.shape[-1]
    first, second, rest = jnp.split(x, [pairs, 2 * pairs], axis=-1)
    points = jnp.stack([first, second], axis=-1)
    turned = jnp.asarray(rotate(points, angle[..., None, :])).astype(x.dtype)
    return jnp.concatenate([turned[..., 0], turned[..., 1], rest], axis=-1)


@attrs.frozen(kw_only=True)
class RelativePose:
    """QCNet's encoding: each key and value, plus how it looks from the query.

    Distance, bearing and relative heading are embedded and added to the keys
    and values. Invariant to moving and rotating the whole scene.

    Every query gets its own keys, so memory is `n_queries * n_keys`;
    pair it with `Nearest` when there are many tokens.
    """

    # Applied to the distance, in the units of `Position.pose`.
    distance: Embedding = Log1p()
    # From the embedded distance, bearing and relative heading to what is added to
    # the keys and the values.
    mlp: MLPConfig

    def make(self, dtype: DTypeLike) -> "RelativePoseEncoder":
        """Build the encoding.

        Args:
          dtype: compute dtype of the projections.

        Returns:
          The module.
        """
        return RelativePoseEncoder(config=self, dtype=dtype)


class RelativePoseEncoder(nn.Module):
    """The module `RelativePose` describes."""

    # How to embed distances.
    config: RelativePose
    # Compute dtype of the projections; the geometry is float32.
    dtype: DTypeLike = jnp.float32

    @nn.compact
    @batched.check("..., $ -> ...")
    def __call__(self, problem: AttentionProblem, *, train: bool) -> AttentionProblem:
        """Add the embedded relative pose to the keys and values.

        Args:
          problem: the attention problem.
          train: forwarded to the MLP.

        Returns:
          A batch of problems with one query each.
        """
        problem = per_query(problem)
        query, key = problem.query_position, problem.key_position
        relative = relative_pose(
            query.xy,
            query.coordinate(Coordinate.HEADING),
            key.xy,
            key.coordinate(Coordinate.HEADING),
        )
        x = jnp.concatenate(
            [self.config.distance(relative[..., 0]), relative[..., 1:]], axis=-1
        )
        outputs = 2 * math.prod(problem.key.shape[-2:])  # a key and a value
        out = self.config.mlp.make(outputs, dtype=self.dtype)(x, train=train)
        to_key, to_value = jnp.split(out, 2, axis=-1)
        return dataclasses.replace(
            problem,
            key=problem.key + to_key.reshape(problem.key.shape),
            value=problem.value + to_value.reshape(problem.value.shape),
        )


type AttentionEncoding = Rotary | RelativePose


# --- the module ---------------------------------------------------------------


@attrs.frozen(kw_only=True)
class AttentionConfig:
    """One attention: heads, who may look at whom, how position gets in."""

    # Attention heads.
    n_heads: int = attrs.field(validator=v.gt(0))
    # Channels per head. Usually the transformer's d_model / n_heads, but any will do.
    head_dim: int = attrs.field(validator=v.gt(0))
    # Rules a key must all pass, besides being valid. None: attend to everything.
    patterns: tuple[Pattern, ...] = attrs.field(default=(), converter=as_tuple)
    # Keep only each query's closest allowed keys. None: keep all.
    neighbors: Nearest | None = None
    # Applied in order, `Rotary` last. None: attention ignores position.
    encodings: tuple[AttentionEncoding, ...] = attrs.field(
        default=(), converter=as_tuple
    )

    def __attrs_post_init__(self) -> None:
        """Check that `Rotary` comes last and fits the heads.

        Rotations cancel to the query-key offset only if everything in the keys is
        rotated. A term added afterwards meets a query rotated by its absolute
        position, which silently breaks translation invariance.

        Raises:
          ValueError: if another encoding follows a `Rotary`, or a head has fewer
            channel pairs than it has frequencies.
        """
        rotary = [isinstance(e, Rotary) for e in self.encodings]
        if rotary != sorted(rotary):
            raise ValueError(
                "Rotary must come last in encodings: a term added to rotated keys "
                "would depend on absolute positions"
            )
        for encoding in self.encodings:
            if isinstance(encoding, Rotary):
                pairs = sum(a.embedding.num_frequencies for a in encoding.axes)
                if 2 * pairs > self.head_dim:
                    raise ValueError(
                        f"Rotary with {pairs} frequencies needs {2 * pairs} channels "
                        f"per head, got head_dim={self.head_dim}"
                    )

    def make(
        self,
        d_model: int,
        *,
        dtype: DTypeLike = jnp.float32,
        kernel: AttentionKernel = AttentionKernel.XLA,
    ) -> "Attention":
        """Build the attention this config describes.

        Args:
          d_model: output features.
          dtype: compute dtype.
          kernel: which implementation solves the attention.

        Returns:
          The module.
        """
        return Attention(config=self, d_model=d_model, dtype=dtype, kernel=kernel)


class Attention(nn.Module):
    """Multi-head attention from queries to keys; see the module docstring.

    Only the update: no norm, no residual.
    """

    # Heads, patterns, neighbours and encodings.
    config: AttentionConfig
    # Output features, the transformer's d_model.
    d_model: int
    # Compute dtype.
    dtype: DTypeLike = jnp.float32
    # Which implementation solves the attention.
    kernel: AttentionKernel = AttentionKernel.XLA

    @nn.compact
    # `key` may have another feature width, so it cannot share `d_model`;
    # `AttentionProblem` checks everything else about it.
    @batched.check("..., n_queries $, ... -> n_queries d_model")
    def __call__(
        self, query: LocatedToken, key: LocatedToken, *, train: bool
    ) -> jax.Array:
        """Attend.

        Args:
          query: `n_queries` tokens that look.
          key: `n_keys` tokens looked at.
          train: forwarded to the encodings.

        Returns:
          `(n_queries, d_model)` updates; zero for a query with nothing to attend to.
        """
        cfg = self.config
        mask = jnp.broadcast_to(
            key.valid[..., None, :], (*query.valid.shape, key.valid.shape[-1])
        ).astype(bool)
        pairs = _all_pairs(query.position, key.position)
        for pattern in cfg.patterns:
            mask = mask & pattern.allowed(*pairs)
        # Made out here, so that their weights are ours and not flax's module's.
        encodings = [encoding.make(self.dtype) for encoding in cfg.encodings]

        def solve(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
            """What flax runs between its input and output projections.

            Args:
              q: `(n_queries, n_heads, head_dim)` projected queries.
              k: `(n_keys, n_heads, head_dim)` projected keys.
              v: `(n_keys, n_heads, head_dim)` projected values.

            Returns:
              `(n_queries, n_heads, head_dim)` attended values.
            """
            problem = AttentionProblem(
                query=q,
                key=k,
                value=v,
                query_position=query.position,
                key_position=key.position,
                mask=mask,
            )
            if cfg.neighbors is not None:
                problem = cfg.neighbors(problem)
            for encode in encodings:
                problem = encode(problem, train=train)
            return fused_attention(
                problem.query,
                problem.key,
                problem.value,
                problem.mask[..., None, :, :],
                self.kernel,
            ).reshape(q.shape)

        out = nn.MultiHeadDotProductAttention(
            num_heads=cfg.n_heads,
            qkv_features=cfg.n_heads * cfg.head_dim,
            out_features=self.d_model,
            dtype=self.dtype,
            attention_fn=solve,
        )(query.feature, key.feature)
        # The projection's bias would otherwise update queries that saw nothing.
        return jnp.where(mask.any(axis=-1)[..., None], out, 0.0)
