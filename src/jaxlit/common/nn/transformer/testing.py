"""Random tokens and scene motions shared by the transformer tests."""

import dataclasses
import enum

import jax
import jax.numpy as jnp
import numpy as np

from jaxlit.common.geometry import rotate
from jaxlit.common.nn.transformer.tokens import LocatedToken, Position


class Grid(enum.Enum):
    """Axis names of the test tokens; the library knows nothing about them."""

    AGENT = enum.auto()
    STEP = enum.auto()


def random_tokens(
    shape: tuple[int, ...], width: int, *, seed: int = 0, invalid: float = 0.2
) -> LocatedToken:
    """Tokens with every position field set, over a 10 x 10 area.

    Steps count along the last token dim; segments along the one before it (all
    zero if there is none).

    Args:
      shape: the token dims.
      width: feature width.
      seed: seeds everything.
      invalid: fraction of tokens marked invalid; each group along the last dim
        keeps its first token valid.

    Returns:
      The tokens.
    """
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-5.0, 5.0, (*shape, 2))
    heading = rng.uniform(-np.pi, np.pi, (*shape, 1))
    valid = rng.random(shape) >= invalid
    valid[..., 0] = True
    index = np.indices(shape)
    segment = index[-2] if len(shape) > 1 else np.zeros(shape, int)
    return LocatedToken(
        feature=jnp.asarray(rng.normal(size=(*shape, width)), jnp.float32),
        position=Position(
            pose=jnp.asarray(np.concatenate([xy, heading], axis=-1), jnp.float32),
            step=jnp.asarray(index[-1], jnp.int32),
            segment=jnp.asarray(segment, jnp.int32),
            chunk=jnp.asarray(index[-1] // 2, jnp.int32),
        ),
        valid=jnp.asarray(valid),
    )


def move_scene(
    tokens: LocatedToken, *, angle: float = 0.0, shift: tuple[float, float] = (0, 0)
) -> LocatedToken:
    """Apply one SE(2) motion to every token's pose: rotate, then shift.

    Args:
      tokens: the scene.
      angle: rotation about the origin, radians.
      shift: translation.

    Returns:
      The moved scene; features are untouched.
    """
    pose = tokens.position.pose
    assert pose is not None
    xy = jnp.asarray(rotate(pose[..., :2], jnp.asarray(angle))) + jnp.asarray(shift)
    moved = jnp.concatenate([xy, pose[..., 2:] + angle], axis=-1)
    return dataclasses.replace(
        tokens, position=dataclasses.replace(tokens.position, pose=moved)
    )


def permute(tokens: LocatedToken, order: jax.Array, axis: int) -> LocatedToken:
    """Reorder whole tokens -- features, positions, validity -- along one dim.

    Args:
      tokens: the tokens.
      order: a permutation of that dim.
      axis: the token dim, counted from the front.

    Returns:
      The reordered tokens.
    """
    return jax.tree.map(lambda x: jnp.take(x, order, axis=axis), tokens)
