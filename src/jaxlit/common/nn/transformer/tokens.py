"""What a transformer consumes: features with positions.

A `LocatedToken` pairs *what* a token is (`feature`) with *where* it is
(`position`). Everything position-dependent -- additive encodings, rotary and
relative encodings, attention patterns -- reads only the `Position`, through
`Coordinate`s named in a config, so any of them works on any tokens that carry
the coordinates it names.

Tokens may sit on a grid, e.g. `(batch, agent, step, d_model)`. `to_sequence` makes
some of the grid's axes the sequence and leaves the rest as batch, which
is how one attention module runs over time, over agents, or over both.
"""

import enum

import jax
import jax.numpy as jnp
from flax import struct

from jaxlit.common.shapes import batched


class Coordinate(enum.Enum):
    """One scalar of a `Position`, for configs to name what they read."""

    X = enum.auto()
    Y = enum.auto()
    # Radians; any branch.
    HEADING = enum.auto()
    STEP = enum.auto()
    SEGMENT = enum.auto()
    CHUNK = enum.auto()


class TokenAxis(enum.Enum):
    """The name of the only axis of a plain sequence or set of tokens.

    Whoever has a grid of tokens names its axes with an enum of their own.
    """

    TOKEN = enum.auto()


@batched.data(pose="3", step="", segment="", chunk="")
@struct.dataclass
class Position:
    """Where tokens are. Fill in what the problem has; the rest stays None.

    A new kind of position is one more field here plus a `Coordinate`.
    """

    # x, y, heading (radians), all tokens in one shared frame.
    pose: jax.Array | None = None
    # Time step; integer, or continuous time.
    step: jax.Array | None = None
    # Which group a token belongs to, e.g. its agent's index.
    segment: jax.Array | None = None
    # Index of the chunk a token was cut into.
    chunk: jax.Array | None = None

    def coordinate(self, which: Coordinate) -> jax.Array:
        """One coordinate of every token.

        Args:
          which: the coordinate.

        Returns:
          One value per token.

        Raises:
          ValueError: if the field holding it is None.
        """
        match which:
            case Coordinate.X | Coordinate.Y | Coordinate.HEADING:
                name, value = "pose", self.pose
            case Coordinate.STEP:
                name, value = "step", self.step
            case Coordinate.SEGMENT:
                name, value = "segment", self.segment
            case Coordinate.CHUNK:
                name, value = "chunk", self.chunk
        if value is None:
            raise ValueError(
                f"the config reads {which.name}, but these tokens have no "
                f"Position.{name}"
            )
        match which:
            case Coordinate.X:
                return value[..., 0]
            case Coordinate.Y:
                return value[..., 1]
            case Coordinate.HEADING:
                return value[..., 2]
            case _:
                return value

    @property
    @batched.check("$ -> 2")
    def xy(self) -> jax.Array:
        """The point each token is at.

        Returns:
          `(2)` x and y.

        Raises:
          ValueError: if `pose` is None.
        """
        return jnp.stack(
            [self.coordinate(Coordinate.X), self.coordinate(Coordinate.Y)], axis=-1
        )


@batched.data(feature="d_model", position="$", valid="")
@struct.dataclass
class LocatedToken:
    """Tokens: what they are, where they are, and which are real."""

    # What each token is; the only field a transformer changes.
    feature: jax.Array
    # Where each token is.
    position: Position
    # Bool: a real token. Attention never reads the others.
    valid: jax.Array


def to_sequence(tokens: LocatedToken, axes: tuple[int, ...]) -> LocatedToken:
    """Make some token dims the sequence, leaving the others as batch.

    Args:
      tokens: the tokens.
      axes: the token dims, counted from the front, that form the sequence.

    Returns:
      Tokens of shape `(*others, sequence)`.
    """
    stop = tokens.valid.ndim
    start = stop - len(axes)
    slots = tuple(range(start, stop))
    moved = jax.tree.map(lambda x: jnp.moveaxis(x, axes, slots), tokens)
    return jax.tree.map(lambda x: jax.lax.collapse(x, start, stop), moved)


def from_sequence(
    feature: jax.Array, axes: tuple[int, ...], *, shape: tuple[int, ...]
) -> jax.Array:
    """Put features computed on `to_sequence`'s tokens back on the grid.

    Args:
      feature: `(*others, sequence, d_model)`.
      axes: the `axes` given to `to_sequence`.
      shape: the token dims before `to_sequence`.

    Returns:
      `(*shape, d_model)`.
    """
    start = len(shape) - len(axes)
    sizes = tuple(shape[axis] for axis in axes)
    split = feature.reshape(*feature.shape[:start], *sizes, feature.shape[-1])
    return jnp.moveaxis(split, tuple(range(start, len(shape))), axes)
