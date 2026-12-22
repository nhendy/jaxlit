"""Tokens, patterns, neighbours, axes, and the transformer built from them."""

import dataclasses
import itertools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict

from jaxlit.common.nn.embedding import Harmonics, OneHot, SinCos
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.common.nn.transformer.attention import (
    AttentionConfig,
    Causal,
    Different,
    Nearest,
    Pattern,
    RelativePose,
    Rotary,
    RotaryAxis,
    Same,
    Within,
)
from jaxlit.common.nn.transformer.encodings import Encode
from jaxlit.common.nn.transformer.kernel import AttentionKernel, fused_attention
from jaxlit.common.nn.transformer.testing import Grid, random_tokens
from jaxlit.common.nn.transformer.tokens import (
    Coordinate,
    LocatedToken,
    Position,
    TokenAxis,
    from_sequence,
    to_sequence,
)
from jaxlit.common.nn.transformer.transformer import (
    CrossAttention,
    FeedForward,
    LayerConfig,
    Norm,
    SelfAttention,
    TransformerConfig,
)
from jaxlit.common.shapes import batched
from jaxlit.testing.fixtures import parameterized_fixture

D_MODEL = 16
GRID = (Grid.AGENT, Grid.STEP)
FF = FeedForward(mlp=MLPConfig(hidden=(64,), norm="none", activation="gelu"))
PLAIN = AttentionConfig(n_heads=2, head_dim=8)
FULL = AttentionConfig(
    n_heads=2,
    head_dim=8,
    neighbors=Nearest(k=3),
    encodings=(
        RelativePose(mlp=MLPConfig(hidden=(16,), norm="layer", activation="gelu")),
        Rotary(
            axes=RotaryAxis(
                on=Coordinate.STEP,
                embedding=SinCos(min_scale=1, max_scale=100, num_frequencies=3),
            )
        ),
    ),
)
TOKENS = random_tokens((2, 3, 4), D_MODEL)
CONTEXT = random_tokens((2, 6), 10, seed=1)


def _returning(spec: str, out: Any) -> Callable[..., Any]:
    """A module-like function that returns `out` whatever it is given.

    Args:
      spec: its shape spec.
      out: what it returns.

    Returns:
      The checked function.
    """

    @batched.check(spec)
    def call(module: Any, tokens: LocatedToken, context: LocatedToken | None) -> Any:
        """Ignore the arguments.

        Args:
          module: stands in for `self`.
          tokens: the tokens.
          context: unused.

        Returns:
          `out`.
        """
        del module, tokens, context
        return out

    return call


def _transformer(*sublayers, n_layers: int = 1, **kwargs) -> TransformerConfig:
    """A transformer on an agents x steps grid.

    Args:
      *sublayers: the layer.
      n_layers: how many layers.
      **kwargs: further `TransformerConfig` fields.

    Returns:
      The config.
    """
    return TransformerConfig(
        d_model=D_MODEL,
        n_layers=n_layers,
        axes=GRID,
        layer=LayerConfig(sublayers=sublayers),
        **kwargs,
    )


@parameterized_fixture
def architecture() -> dict[str, TransformerConfig]:
    """The usual architectures, as lists of sublayers.

    Returns:
      Configs by name; the fixture yields one per test.
    """
    causal = AttentionConfig(n_heads=2, head_dim=8, patterns=Causal(on=Coordinate.STEP))
    return {
        "encoder": _transformer(
            SelfAttention(config=PLAIN),
            FF,
            encodings=(
                Encode(on=Coordinate.SEGMENT, embedding=OneHot(num_classes=3)),
                Encode(
                    on=(Coordinate.X, Coordinate.HEADING),
                    embedding=SinCos(min_scale=0.1, max_scale=10, num_frequencies=4),
                    mlp=MLPConfig(hidden=(8,), norm="layer", activation="gelu"),
                ),
            ),
        ),
        "decoder": _transformer(
            SelfAttention(config=causal), CrossAttention(config=FULL), FF
        ),
        "factorized": _transformer(
            SelfAttention(over=Grid.STEP, config=causal),
            SelfAttention(over=Grid.AGENT, config=FULL),
            FF,
            n_layers=2,
        ),
    }


# --- tokens -------------------------------------------------------------------


def test_missing_position_names_the_field() -> None:
    """Reading an absent coordinate says which field to fill in."""
    with pytest.raises(ValueError, match=r"reads STEP.*Position\.step"):
        Position(pose=jnp.zeros((4, 3))).coordinate(Coordinate.STEP)


def test_token_shapes_are_checked() -> None:
    """A position field that does not match the features is rejected."""
    with pytest.raises(ValueError, match=r"position\.step"):
        dataclasses.replace(TOKENS, position=Position(step=jnp.zeros((2, 3, 5))))


# --- patterns and neighbours --------------------------------------------------


def _scalar(p: Position, c: Coordinate, i: int) -> float:
    """One token's coordinate.

    Args:
      p: positions of one sequence.
      c: the coordinate.
      i: the token.

    Returns:
      The value.
    """
    return float(p.coordinate(c)[i])


@pytest.mark.parametrize(
    "pattern",
    [
        Causal(on=Coordinate.STEP),
        Same(on=Coordinate.CHUNK),
        Different(on=Coordinate.CHUNK),
        Within(radius=4.0),
    ],
    ids=lambda p: type(p).__name__.lower(),
)
def test_patterns_match_a_loop(pattern: Pattern) -> None:
    """Every pattern agrees with its definition, pair by pair.

    Args:
      pattern: the pattern under test.
    """
    q = random_tokens((5,), 1, seed=2).position
    k = random_tokens((7,), 1, seed=3).position
    got = np.asarray(
        pattern.allowed(
            jax.tree.map(lambda x: x[:, None], q), jax.tree.map(lambda x: x[None], k)
        )
    )
    assert got.shape == (5, 7)
    assert got.any() and not got.all()
    for i, j in itertools.product(range(5), range(7)):
        match pattern:
            case Causal(on=on):
                want = _scalar(k, on, j) <= _scalar(q, on, i)
            case Same(on=on):
                want = _scalar(k, on, j) == _scalar(q, on, i)
            case Different(on=on):
                want = _scalar(k, on, j) != _scalar(q, on, i)
            case Within(radius=radius):
                dx, dy = (
                    _scalar(q, c, i) - _scalar(k, c, j) for c in list(Coordinate)[:2]
                )
                d = np.hypot(dx, dy)
                want = d <= radius
        assert got[i, j] == want, (i, j)


def _attend(
    config: AttentionConfig, *calls: tuple[LocatedToken, LocatedToken]
) -> list[np.ndarray]:
    """Apply one random initialization of an attention to several inputs.

    Args:
      config: the attention.
      *calls: `(query, key)` pairs.

    Returns:
      One update array per call.
    """
    model = config.make(D_MODEL)
    params = model.init(jax.random.key(0), *calls[0], train=False)
    return [np.asarray(model.apply(params, q, k, train=False)) for q, k in calls]


def test_masked_keys_are_invisible() -> None:
    """Changing what a pattern or validity hides changes nothing; changing what
    it shows does."""
    tokens = random_tokens((8,), D_MODEL, invalid=0.4)
    assert not tokens.valid.all()
    config = AttentionConfig(n_heads=2, head_dim=8, patterns=Causal(on=Coordinate.STEP))
    query = jax.tree.map(lambda x: x[2:3], tokens)
    hidden = ~tokens.valid | (jnp.arange(8) > 2)
    noisy, loud = (
        dataclasses.replace(tokens, feature=tokens.feature + 9.0 * m[:, None])
        for m in (hidden, ~hidden)
    )
    base, same, other = _attend(config, (query, tokens), (query, noisy), (query, loud))
    np.testing.assert_array_equal(base, same)
    assert not np.allclose(base, other)


@pytest.mark.parametrize("k", [8, 50])
def test_enough_neighbours_is_dense_attention(k: int) -> None:
    """`Nearest` with room for every key changes nothing.

    Args:
      k: neighbours kept, at least the number of keys.
    """
    tokens = random_tokens((2, 8), D_MODEL)
    encodings = FULL.encodings
    dense, nearest = (
        _attend(
            AttentionConfig(n_heads=2, head_dim=8, encodings=encodings, neighbors=n),
            (tokens, tokens),
        )[0]
        for n in (None, Nearest(k=k))
    )
    np.testing.assert_allclose(nearest, dense, atol=1e-5)


def test_nearest_keeps_the_closest_allowed_keys() -> None:
    """Only a query's `k` closest valid keys can change its output."""
    tokens = random_tokens((9,), D_MODEL, seed=6)
    query = jax.tree.map(lambda x: x[:1], tokens)
    d = np.linalg.norm(np.asarray(tokens.position.xy - query.position.xy), axis=-1)
    d[~np.asarray(tokens.valid)] = np.inf
    near = set(np.argsort(d)[:3].tolist())
    config = AttentionConfig(n_heads=2, head_dim=8, neighbors=Nearest(k=3))
    changed = [
        (query, dataclasses.replace(tokens, feature=tokens.feature.at[j].add(5.0)))
        for j in range(9)
    ]
    base, *outs = _attend(config, (query, tokens), *changed)
    assert {j for j, out in enumerate(outs) if not np.allclose(out, base)} == near


def test_nothing_to_attend_to_is_a_zero_update() -> None:
    """A query with no valid key gets exactly zero, with finite gradients."""
    tokens = random_tokens((4,), D_MODEL)
    empty = dataclasses.replace(tokens, valid=jnp.zeros(4, bool))
    for config in (PLAIN, FULL):
        model = config.make(D_MODEL)
        params = model.init(jax.random.key(0), tokens, empty, train=False)
        assert not np.asarray(model.apply(params, tokens, empty, train=False)).any()
        grads = jax.grad(
            lambda p, model=model: model.apply(p, tokens, empty, train=False).sum()
        )(params)
        assert all(np.isfinite(g).all() for g in jax.tree.leaves(grads))


# --- axes ---------------------------------------------------------------------


@pytest.mark.parametrize("extra", ["plain", "causal_rotary_relative"])
@pytest.mark.parametrize(
    ("axis", "group_by"),
    [(Grid.STEP, Coordinate.SEGMENT), (Grid.AGENT, Coordinate.STEP)],
    ids=["over_steps", "over_agents"],
)
def test_over_an_axis_is_masked_joint_attention(
    axis: Grid, group_by: Coordinate, extra: str
) -> None:
    """`over=axis` gives what joint attention masked to that axis' groups gives.

    Args:
      axis: the axis attended over.
      group_by: the coordinate shared by the tokens along it.
      extra: which patterns and encodings to add to both.
    """
    patterns: tuple[Pattern, ...] = ()
    encodings = ()
    if extra != "plain":
        patterns, encodings = (Causal(on=Coordinate.STEP),), FULL.encodings
    over = _transformer(
        SelfAttention(
            over=axis,
            config=AttentionConfig(
                n_heads=2, head_dim=8, patterns=patterns, encodings=encodings
            ),
        )
    )
    masked = _transformer(
        SelfAttention(
            config=AttentionConfig(
                n_heads=2,
                head_dim=8,
                patterns=(*patterns, Same(on=group_by)),
                encodings=encodings,
            )
        )
    )
    params = over.make().init(jax.random.key(0), TOKENS, train=False)
    a, b = (c.make().apply(params, TOKENS, train=False).feature for c in (over, masked))  # ty: ignore[missing-union-attribute]
    np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize(
    ("axes", "order", "shape"),
    [
        ((1,), "bsa", (2, 4, 3)),
        ((2,), "bas", (2, 3, 4)),
        ((1, 2), "bas", (2, 12)),
        ((2, 1), "bsa", (2, 12)),
        ((0, 2), "abs", (3, 8)),
        ((0, 1, 2), "bas", (24,)),
    ],
    ids=str,
)
def test_to_sequence_and_back(
    axes: tuple[int, ...], order: str, shape: tuple[int, ...]
) -> None:
    """Chosen dims become the sequence in every array, and features come back.

    Args:
      axes: the dims that form the sequence.
      order: the token dims `b`, `a`, `s` as they should be ordered.
      shape: the token dims expected.
    """
    sequence = to_sequence(TOKENS, axes)
    feature = jnp.einsum(f"basd->{order}d", TOKENS.feature).reshape(*shape, D_MODEL)
    np.testing.assert_array_equal(sequence.feature, feature)
    valid = jnp.einsum(f"bas->{order}", TOKENS.valid.astype(int)).reshape(shape)
    np.testing.assert_array_equal(sequence.valid, valid)
    back = from_sequence(sequence.feature, axes, shape=(2, 3, 4))
    np.testing.assert_array_equal(back, TOKENS.feature)


@pytest.mark.parametrize("batch", [(), (6,), (2, 3), (1, 2, 1, 3)], ids=str)
def test_any_number_of_batch_dims(batch: tuple[int, ...]) -> None:
    """Reshaping the batch dims reshapes the output and changes nothing else.

    Args:
      batch: the dims before the token grid.
    """
    size = math.prod(batch)
    tokens = random_tokens((size, 3, 4), D_MODEL)
    context = random_tokens((size, 5), D_MODEL, seed=1)
    model = _transformer(
        SelfAttention(over=Grid.STEP, config=PLAIN),
        SelfAttention(over=Grid.AGENT, config=FULL),
        CrossAttention(config=FULL),
        FF,
    ).make()
    want, params = model.init_with_output(
        jax.random.key(0), tokens, context, train=False
    )
    reshaped = jax.tree.map(
        lambda x: x.reshape(*batch, *x.shape[1:]), (tokens, context)
    )
    # Linen's `apply` is typed as maybe returning `(out, mutated)`; it does not here.
    got: Any = model.apply(params, *reshaped, train=False)
    np.testing.assert_allclose(
        got.feature, want.feature.reshape(got.feature.shape), atol=1e-5
    )
    assert got.feature.shape == (*batch, 3, 4, D_MODEL)


def test_factorized_attention_reaches_everything_in_two_hops() -> None:
    """Time alone keeps agents apart; time then agents connects every pair."""
    time = SelfAttention(over=Grid.STEP, config=PLAIN)
    agents = SelfAttention(over=Grid.AGENT, config=PLAIN)
    tokens = random_tokens((3, 4), D_MODEL, invalid=0.0)

    def reach(config: TransformerConfig) -> np.ndarray:
        """Which outputs agent 0's first token influences.

        Args:
          config: the transformer.

        Returns:
          `(agents, steps)` bool.
        """
        model = config.make()
        params = model.init(jax.random.key(0), tokens, train=False)
        x = dataclasses.replace(tokens, feature=tokens.feature.at[0, 0, 0].add(3.0))
        a, b = (model.apply(params, t, train=False).feature for t in (tokens, x))  # ty: ignore[missing-union-attribute]
        return np.asarray(jnp.abs(a - b).max(axis=-1) > 1e-6)

    only_time = reach(_transformer(time))
    assert only_time[0].all() and not only_time[1:].any()
    assert reach(_transformer(time, agents)).all()


# --- transformer --------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=["f32", "bf16"])
def test_architectures_train(architecture: TransformerConfig, dtype: jnp.dtype) -> None:
    """Every architecture jits and differentiates, keeps float32 weights, computes
    in `dtype`, uses all its weights, and touches only the features.

    Args:
      architecture: the transformer.
      dtype: compute dtype.
    """
    model = architecture.make(dtype=dtype)
    params = model.init(jax.random.key(0), TOKENS, CONTEXT, train=False)
    assert all(p.dtype == jnp.float32 for p in jax.tree.leaves(params))
    out = jax.jit(lambda p: model.apply(p, TOKENS, CONTEXT, train=False))(params)
    assert out.feature.shape == TOKENS.feature.shape
    assert out.feature.dtype == dtype
    jax.tree.map(np.testing.assert_array_equal, out.position, TOKENS.position)
    np.testing.assert_array_equal(out.valid, TOKENS.valid)

    def loss(p) -> jax.Array:
        """A scalar that weighs every output differently.

        Args:
          p: the parameters.

        Returns:
          The scalar.
        """
        y = model.apply(p, TOKENS, CONTEXT, train=True).feature.astype(jnp.float32)  # ty: ignore[missing-union-attribute]
        return (y * jnp.arange(y.size).reshape(y.shape) / y.size).sum()

    grads = jax.tree_util.tree_leaves_with_path(jax.jit(jax.grad(loss))(params))
    for path, g in grads:
        assert np.isfinite(g).all(), jax.tree_util.keystr(path)
        assert np.abs(g).max() > 0, jax.tree_util.keystr(path)


def test_encoder_decoder() -> None:
    """One transformer's output is another's context."""
    encoder = TransformerConfig(
        d_model=D_MODEL,
        n_layers=1,
        layer=LayerConfig(sublayers=(SelfAttention(config=PLAIN), FF)),
    ).make()
    decoder = _transformer(SelfAttention(config=PLAIN), CrossAttention(config=FULL))
    source = random_tokens((2, 6), D_MODEL, seed=4)
    memory, _ = encoder.init_with_output(jax.random.key(0), source, train=False)
    out, _ = decoder.make().init_with_output(
        jax.random.key(1), TOKENS, memory, train=False
    )
    assert out.feature.shape == TOKENS.feature.shape


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: _transformer(SelfAttention(over=TokenAxis.TOKEN, config=PLAIN)),
            "TOKEN",
        ),
        (lambda: _transformer(SelfAttention(over=(), config=PLAIN)), "over"),
        (lambda: LayerConfig(sublayers=()), "sublayers"),
        (
            lambda: AttentionConfig(
                n_heads=2, head_dim=8, encodings=FULL.encodings[::-1]
            ),
            "Rotary must come last",
        ),
        (
            lambda: RotaryAxis(
                on=Coordinate.HEADING,
                embedding=SinCos(min_scale=1, max_scale=2, num_frequencies=2),
            ),
            "Harmonics",
        ),
        (
            lambda: _transformer(
                SelfAttention(
                    config=AttentionConfig(
                        n_heads=8,
                        head_dim=2,
                        encodings=Rotary(
                            axes=tuple(
                                RotaryAxis(on=c, embedding=Harmonics(num_frequencies=1))
                                for c in (Coordinate.X, Coordinate.Y)
                            )
                        ),
                    )
                )
            ),
            "channels",
        ),
    ],
    ids=[
        "axis",
        "no_axis",
        "empty",
        "rotary_order",
        "heading",
        "head_dim",
    ],
)
def test_bad_configs_fail_when_built(build, message: str) -> None:
    """Configs that cannot work are rejected before any array exists.

    Args:
      build: makes the config.
      message: what the error must mention.
    """
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize(
    "out",
    [
        random_tokens((2, 3, 4), D_MODEL + 1),
        random_tokens((2, 3, 5), D_MODEL),
        random_tokens((3, 4), D_MODEL),
    ],
    ids=["features", "grid", "batch"],
)
def test_specs_tie_the_output_to_the_input(out: LocatedToken) -> None:
    """The specs the modules use reject an output of any other shape.

    Args:
      out: tokens unlike `TOKENS` in one way.
    """
    with pytest.raises(ValueError, match="output 0"):
        _returning("..., $, ... -> $", out)(None, TOKENS, None)
    with pytest.raises(ValueError, match="output 0"):
        _returning("..., $, ... -> d_model", out.feature)(None, TOKENS, None)


def test_attention_rejects_mismatched_keys() -> None:
    """Keys of another batch fail; keys of another width are fine."""
    queries = random_tokens((2, 5), D_MODEL)
    model = AttentionConfig(n_heads=2, head_dim=4).make(D_MODEL)

    def run(keys: LocatedToken) -> jax.Array:
        """Attend from `queries`.

        Args:
          keys: what to look at.

        Returns:
          The updates.
        """
        return model.init_with_output(jax.random.key(0), queries, keys, train=False)[0]

    assert run(random_tokens((2, 7), D_MODEL + 3)).shape == (2, 5, D_MODEL)
    for batch in ((3,), (1,), ()):
        with pytest.raises(ValueError):
            run(random_tokens((*batch, 7), D_MODEL))


@pytest.mark.parametrize(
    "mask", [(2, 1, 5, 6), (2, 3, 5, 7), (3, 5, 7), (5, 7), (3, 1, 5, 7)], ids=str
)
def test_fused_attention_rejects_a_mask_of_another_size(mask: tuple[int, ...]) -> None:
    """The mask must fit 2 heads, 5 queries and 7 keys, in a batch of 2.

    Args:
      mask: a wrong shape.
    """
    query, key = jnp.ones((2, 5, 2, 4)), jnp.ones((2, 7, 2, 4))
    right = jnp.ones((2, 1, 5, 7), bool)
    assert fused_attention(query, key, key, right, AttentionKernel.XLA).shape == (
        (2, 5, 2, 4)
    )
    with pytest.raises(ValueError):
        fused_attention(query, key, key, jnp.ones(mask, bool), AttentionKernel.XLA)


def test_xy_has_the_tokens_batch_dims() -> None:
    """`xy` is the first two entries of `pose`, on any grid."""
    position = TOKENS.position
    assert position.pose is not None
    np.testing.assert_array_equal(position.xy, position.pose[..., :2])


def test_norms_and_mlps_are_configurable() -> None:
    """RMS norm replaces every layer norm, and a batch norm deep inside an
    attention encoding sees `train`."""
    batch_norm = MLPConfig(hidden=(16,), norm="batch", activation="relu")
    attention = AttentionConfig(
        n_heads=2, head_dim=8, encodings=RelativePose(mlp=batch_norm)
    )
    model = _transformer(SelfAttention(config=attention), FF, norm=Norm.RMS).make()
    variables = model.init(jax.random.key(0), TOKENS, train=False)
    names = {k for path in flatten_dict(variables["params"]) for k in path}
    assert "LayerNorm_0" not in names
    assert set(variables["params"]["final_norm"]) == {"scale"}
    _, updated = model.apply(variables, TOKENS, train=True, mutable=["batch_stats"])
    before = jax.tree.leaves(variables["batch_stats"])
    after = jax.tree.leaves(updated["batch_stats"])
    assert all(not np.allclose(a, b) for a, b in zip(before, after, strict=True))


def test_heads_need_not_split_d_model() -> None:
    """`n_heads * head_dim` is free; the output is projected back to `d_model`."""
    config = _transformer(SelfAttention(config=AttentionConfig(n_heads=3, head_dim=7)))
    out, _ = config.make().init_with_output(jax.random.key(0), TOKENS, train=False)
    assert out.feature.shape == TOKENS.feature.shape


def test_bad_inputs_are_explained() -> None:
    """Missing contexts, positions and widths each say what is wrong."""
    key = jax.random.key(0)
    cross = _transformer(CrossAttention(config=PLAIN)).make()
    with pytest.raises(ValueError, match="needs a context"):
        cross.init(key, TOKENS, train=False)
    with pytest.raises(ValueError, match="batch dims"):
        cross.init(key, TOKENS, random_tokens((3, 6), 10), train=False)
    plain = _transformer(SelfAttention(config=FULL)).make()
    with pytest.raises(ValueError, match="Position.pose"):
        bare = dataclasses.replace(TOKENS, position=Position())
        plain.init(key, bare, train=False)
    with pytest.raises(ValueError, match="wide"):
        plain.init(key, random_tokens((2, 3, 4), 5), train=False)
