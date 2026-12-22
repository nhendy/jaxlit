"""What a transformer must not care about: the scene's frame and token order.

* SE(2): with only relative encodings, moving and rotating the whole scene
  leaves every output unchanged. Rotary positions promise less: translation only.
* Permutation: reordering tokens reorders outputs (equivariance); reordering the
  context changes nothing (invariance).

Each invariance is paired with a case that must break it. Without those, a model
that ignored positions altogether would pass.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.common.nn.embedding import Harmonics, Identity, SinCos
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.common.nn.transformer.attention import (
    AttentionConfig,
    Causal,
    Different,
    Nearest,
    RelativePose,
    Rotary,
    RotaryAxis,
    Within,
)
from jaxlit.common.nn.transformer.encodings import Encode
from jaxlit.common.nn.transformer.testing import (
    Grid,
    move_scene,
    permute,
    random_tokens,
)
from jaxlit.common.nn.transformer.tokens import Coordinate, LocatedToken, Position
from jaxlit.common.nn.transformer.transformer import (
    CrossAttention,
    FeedForward,
    LayerConfig,
    SelfAttention,
    TransformerConfig,
)
from jaxlit.testing.fixtures import parameterized_fixture

D_MODEL, HEADS, HEAD_DIM = 24, 2, 12
AGENTS, STEPS = 5, 4
ATOL = 2e-4

XY = (Coordinate.X, Coordinate.Y)
METRES = SinCos(min_scale=1.0, max_scale=20.0, num_frequencies=2)
RELATIVE = RelativePose(
    distance=SinCos(min_scale=0.5, max_scale=20.0, num_frequencies=6),
    mlp=MLPConfig(hidden=(24,), norm="layer", activation="gelu"),
)
ROTARY_XY = Rotary(axes=tuple(RotaryAxis(on=c, embedding=METRES) for c in XY))
ROTARY_POSE = Rotary(
    axes=(
        *ROTARY_XY.axes,
        RotaryAxis(on=Coordinate.HEADING, embedding=Harmonics(num_frequencies=2)),
    )
)
ROTARY_STEP = Rotary(
    axes=RotaryAxis(
        on=Coordinate.STEP,
        embedding=SinCos(min_scale=1.0, max_scale=100.0, num_frequencies=4),
    )
)


def _config(*attentions: SelfAttention | CrossAttention, **kwargs) -> TransformerConfig:
    """Two layers of the given attentions, then a feed-forward, on agents x steps.

    Args:
      *attentions: the layer's attentions.
      **kwargs: further `TransformerConfig` fields.

    Returns:
      The config.
    """
    return TransformerConfig(
        d_model=D_MODEL,
        n_layers=2,
        axes=(Grid.AGENT, Grid.STEP),
        layer=LayerConfig(
            sublayers=(
                *attentions,
                FeedForward(
                    mlp=MLPConfig(hidden=(48,), norm="none", activation="gelu")
                ),
            )
        ),
        **kwargs,
    )


def _joint(**kwargs) -> SelfAttention:
    """Self-attention over every token.

    Args:
      **kwargs: `AttentionConfig` fields besides `n_heads`.

    Returns:
      The sublayer.
    """
    return SelfAttention(
        config=AttentionConfig(n_heads=HEADS, head_dim=HEAD_DIM, **kwargs)
    )


def _over(axis: Grid, **kwargs) -> SelfAttention:
    """Self-attention over one axis.

    Args:
      axis: the axis.
      **kwargs: `AttentionConfig` fields besides `n_heads`.

    Returns:
      The sublayer.
    """
    return SelfAttention(
        over=axis, config=AttentionConfig(n_heads=HEADS, head_dim=HEAD_DIM, **kwargs)
    )


def _cross(**kwargs) -> CrossAttention:
    """Cross-attention.

    Args:
      **kwargs: `AttentionConfig` fields besides `n_heads`.

    Returns:
      The sublayer.
    """
    return CrossAttention(
        config=AttentionConfig(n_heads=HEADS, head_dim=HEAD_DIM, **kwargs)
    )


FACTORIZED = _config(
    _over(
        Grid.STEP,
        patterns=Causal(on=Coordinate.STEP),
        encodings=(RELATIVE, ROTARY_STEP),
    ),
    _over(Grid.AGENT, neighbors=Nearest(k=3), encodings=RELATIVE),
)


@parameterized_fixture
def se2_invariant() -> dict[str, TransformerConfig]:
    """Configs that read positions only relative to one another.

    Returns:
      Configs by name; the fixture yields one per test.
    """
    return {
        "relative": _config(_joint(encodings=RELATIVE)),
        "relative_nearest": _config(_joint(neighbors=Nearest(k=6), encodings=RELATIVE)),
        "relative_within": _config(
            _joint(patterns=Within(radius=4.0), encodings=RELATIVE)
        ),
        # Neighbours and radii are distances, so they are invariant on their own.
        "nearest_only": _config(_joint(neighbors=Nearest(k=4))),
        "factorized": FACTORIZED,
        "cross": _config(_cross(encodings=RELATIVE)),
    }


@parameterized_fixture
def translation_only() -> dict[str, TransformerConfig]:
    """Configs invariant to moving the scene, but not to rotating it.

    Returns:
      Configs by name; the fixture yields one per test.
    """
    return {
        "rotary_xy": _config(_joint(encodings=ROTARY_XY)),
        "rotary_pose": _config(_joint(encodings=ROTARY_POSE)),
        "rotary_pose_cross": _config(_cross(encodings=ROTARY_POSE)),
        "rotary_and_relative": _config(_joint(encodings=(RELATIVE, ROTARY_XY))),
    }


@parameterized_fixture
def frame_dependent() -> dict[str, TransformerConfig]:
    """Configs with an absolute encoding, which must notice any motion.

    Returns:
      Configs by name; the fixture yields one per test.
    """
    return {
        "identity": _config(
            _joint(encodings=RELATIVE), encodings=Encode(on=XY, embedding=Identity())
        ),
        "sincos": _config(
            _joint(encodings=RELATIVE),
            encodings=Encode(
                on=XY, embedding=SinCos(min_scale=0.5, max_scale=20, num_frequencies=4)
            ),
        ),
    }


@parameterized_fixture
def any_config() -> dict[str, TransformerConfig]:
    """One config per way of reading positions, for permutation tests.

    Returns:
      Configs by name; the fixture yields one per test.
    """
    return {
        "no_position": _config(_joint()),
        "additive": _config(
            _joint(),
            encodings=Encode(on=(*XY, Coordinate.HEADING), embedding=Identity()),
        ),
        "rotary": _config(_joint(encodings=(ROTARY_POSE, ROTARY_STEP))),
        "relative": _config(_joint(encodings=RELATIVE)),
        "nearest": _config(_joint(neighbors=Nearest(k=6), encodings=RELATIVE)),
        "patterns": _config(
            _joint(
                patterns=(
                    Causal(on=Coordinate.STEP),
                    Different(on=Coordinate.SEGMENT),
                )
            )
        ),
        "factorized": FACTORIZED,
        "cross": _config(_joint(), _cross(encodings=RELATIVE)),
    }


TOKENS = random_tokens((2, AGENTS, STEPS), D_MODEL)
CONTEXT = random_tokens((2, 7), D_MODEL, seed=1)


def _run(config: TransformerConfig, *calls: tuple[LocatedToken, LocatedToken]):
    """Apply one random initialization to several inputs.

    Args:
      config: the transformer.
      *calls: `(tokens, context)` pairs.

    Returns:
      One numpy feature array per call.
    """
    model = config.make()
    params = model.init(jax.random.key(0), *calls[0], train=False)
    apply = jax.jit(lambda t, c: model.apply(params, t, c, train=False).feature)  # ty: ignore[missing-union-attribute]
    return [np.asarray(apply(t, c)) for t, c in calls]


def _moved(**motion) -> tuple[LocatedToken, LocatedToken]:
    """The tokens and their context after one motion of the whole scene.

    Args:
      **motion: `move_scene`'s `angle` and `shift`.

    Returns:
      `(tokens, context)`.
    """
    return move_scene(TOKENS, **motion), move_scene(CONTEXT, **motion)


# --- SE(2) --------------------------------------------------------------------


@pytest.mark.parametrize(
    "motion",
    [
        {"shift": (7.0, -3.0)},
        {"angle": 0.7},
        {"angle": np.pi},
        {"angle": -2.5, "shift": (-11.0, 4.0)},
    ],
    ids=["shift", "rotate", "half_turn", "both"],
)
def test_se2_invariance(se2_invariant: TransformerConfig, motion: dict) -> None:
    """Moving and rotating the whole scene changes no output.

    Args:
      se2_invariant: a config with only relative encodings.
      motion: the SE(2) motion.
    """
    before, after = _run(se2_invariant, (TOKENS, CONTEXT), _moved(**motion))
    np.testing.assert_allclose(after, before, atol=ATOL)


def test_se2_invariant_models_still_see_positions(
    se2_invariant: TransformerConfig,
) -> None:
    """Moving one token alone does change the outputs: the invariance above is
    not blindness.

    Args:
      se2_invariant: a config with only relative encodings.
    """
    pose = TOKENS.position.pose
    assert pose is not None
    moved = dataclasses.replace(
        TOKENS,
        position=dataclasses.replace(
            TOKENS.position, pose=pose.at[:, 0, 0].add(jnp.array([3.0, 3.0, 1.0]))
        ),
    )
    before, after = _run(se2_invariant, (TOKENS, CONTEXT), (moved, CONTEXT))
    assert np.abs(after - before).max() > 10 * ATOL


def test_rotary_is_translation_invariant_only(
    translation_only: TransformerConfig,
) -> None:
    """RoPE on x and y sees offsets: a shift cancels, a rotation does not.

    Args:
      translation_only: a config with rotary x and y.
    """
    before, shifted, rotated = _run(
        translation_only,
        (TOKENS, CONTEXT),
        _moved(shift=(7.0, -3.0)),
        _moved(angle=0.7),
    )
    np.testing.assert_allclose(shifted, before, atol=ATOL)
    assert np.abs(rotated - before).max() > 10 * ATOL


@pytest.mark.parametrize(
    "motion", [{"shift": (7.0, -3.0)}, {"angle": 0.7}], ids=["shift", "rotate"]
)
def test_absolute_encodings_break_se2_invariance(
    frame_dependent: TransformerConfig, motion: dict
) -> None:
    """An absolute encoding notices the frame, whatever the attention does.

    Args:
      frame_dependent: a config with an absolute encoding.
      motion: the SE(2) motion.
    """
    before, after = _run(frame_dependent, (TOKENS, CONTEXT), _moved(**motion))
    assert np.abs(after - before).max() > 10 * ATOL


@pytest.mark.parametrize("turns", [1, -2])
def test_headings_wrap(turns: int) -> None:
    """Adding whole turns to headings changes nothing, for every encoding.

    Args:
      turns: how many turns, added to every other token.
    """
    config = _config(
        _joint(encodings=(RELATIVE, ROTARY_POSE)),
        encodings=Encode(on=Coordinate.HEADING, embedding=Identity()),
    )
    pose = TOKENS.position.pose
    assert pose is not None
    wrapped = dataclasses.replace(
        TOKENS,
        position=dataclasses.replace(
            TOKENS.position, pose=pose.at[:, ::2, :, 2].add(turns * 2 * np.pi)
        ),
    )
    before, after = _run(config, (TOKENS, CONTEXT), (wrapped, CONTEXT))
    np.testing.assert_allclose(after, before, atol=ATOL)


def test_rotary_steps_are_time_shift_invariant() -> None:
    """RoPE on steps: starting the clock later changes nothing."""
    config = _config(_joint(encodings=ROTARY_STEP, patterns=Causal(on=Coordinate.STEP)))
    step = TOKENS.position.step
    assert step is not None
    later = dataclasses.replace(
        TOKENS, position=dataclasses.replace(TOKENS.position, step=step + 50)
    )
    before, after = _run(config, (TOKENS, CONTEXT), (later, CONTEXT))
    np.testing.assert_allclose(after, before, atol=ATOL)


# --- permutation --------------------------------------------------------------


@pytest.mark.parametrize("axis", [1, 2], ids=["agents", "steps"])
def test_permutation_equivariance(any_config: TransformerConfig, axis: int) -> None:
    """Reordering tokens, positions included, reorders the outputs alike.

    Args:
      any_config: any transformer.
      axis: the token dim to reorder.
    """
    order = jax.random.permutation(jax.random.key(3), TOKENS.valid.shape[axis])
    before, after = _run(
        any_config, (TOKENS, CONTEXT), (permute(TOKENS, order, axis), CONTEXT)
    )
    np.testing.assert_allclose(after, np.take(before, order, axis=axis), atol=ATOL)


def test_joint_attention_is_equivariant_across_the_whole_grid() -> None:
    """Joint attention sees a set: any reordering of all tokens, not only of rows
    or columns, reorders the outputs."""
    config = _config(_joint(encodings=(RELATIVE, ROTARY_STEP)))
    order = jax.random.permutation(jax.random.key(4), AGENTS * STEPS)

    def shuffle(x: jax.Array) -> jax.Array:
        """Reorder across both token dims.

        Args:
          x: `(b, agents, steps, *rest)`.

        Returns:
          The same shape, reordered.
        """
        flat = x.reshape(x.shape[0], AGENTS * STEPS, *x.shape[3:])
        return flat[:, order].reshape(x.shape)

    shuffled = jax.tree.map(shuffle, TOKENS)
    before, after = _run(config, (TOKENS, CONTEXT), (shuffled, CONTEXT))
    np.testing.assert_allclose(after, np.asarray(shuffle(before)), atol=ATOL)


def test_context_permutation_invariance() -> None:
    """The context is a set: its order changes nothing."""
    config = _config(_cross(encodings=(RELATIVE, ROTARY_POSE), neighbors=Nearest(k=5)))
    order = jax.random.permutation(jax.random.key(5), CONTEXT.valid.shape[1])
    before, after = _run(
        config, (TOKENS, CONTEXT), (TOKENS, permute(CONTEXT, order, 1))
    )
    np.testing.assert_allclose(after, before, atol=ATOL)


def test_order_matters_only_through_positions() -> None:
    """Reordering features while positions stay put is a different input."""
    config = _config(_joint(encodings=RELATIVE))
    order = jnp.roll(jnp.arange(AGENTS), 1)
    swapped = dataclasses.replace(
        TOKENS, feature=jnp.take(TOKENS.feature, order, axis=1)
    )
    before, after = _run(config, (TOKENS, CONTEXT), (swapped, CONTEXT))
    assert np.abs(after - np.take(before, order, axis=1)).max() > 10 * ATOL


def test_positions_are_optional() -> None:
    """Tokens without any position run through a position-free transformer."""
    bare = dataclasses.replace(TOKENS, position=Position())
    (out,) = _run(_config(_joint()), (bare, CONTEXT))
    assert np.isfinite(out).all()
