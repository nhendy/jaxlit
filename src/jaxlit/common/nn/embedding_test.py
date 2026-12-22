"""Embeddings: the shared contract, then what each one promises."""

from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.common.nn.embedding import (
    Embedding,
    Harmonics,
    Identity,
    Log1p,
    OneHot,
    SinCos,
)
from jaxlit.testing.fixtures import parameterized_fixture

SINCOS = SinCos(min_scale=0.5, max_scale=200.0, num_frequencies=16)


@parameterized_fixture
def embedding() -> dict[str, Embedding]:
    """One of each embedding.

    Returns:
      Embeddings by name; the fixture yields one per test.
    """
    return {
        "sincos": SINCOS,
        "harmonics": Harmonics(num_frequencies=3),
        "one_hot": OneHot(num_classes=5),
        "identity": Identity(),
        "log1p": Log1p(scale=2.0),
    }


# --- shared contract ----------------------------------------------------------


@pytest.mark.parametrize("shape", [(), (3,), (2, 0), (2, 3, 4)], ids=str)
@pytest.mark.parametrize("xnp", [np, jnp], ids=["numpy", "jax"])
def test_appends_embed_dim_and_keeps_the_module(
    embedding: Embedding, xnp: ModuleType, shape: tuple[int, ...]
) -> None:
    """`(*n)` becomes `(*n, embed_dim)`, float32 for integers, same module.

    Args:
      embedding: the embedding under test.
      xnp: the input's array module.
      shape: the input's shape.
    """
    out = embedding(xnp.ones(shape, dtype=xnp.int32))
    assert out.shape == (*shape, embedding.embed_dim)
    assert out.dtype == np.float32
    assert isinstance(out, jax.Array) == (xnp is jnp)


def test_jit_matches_numpy(embedding: Embedding) -> None:
    """Tracing works and agrees with numpy.

    Args:
      embedding: the embedding under test.
    """
    x = np.arange(-3, 7)
    np.testing.assert_allclose(jax.jit(embedding)(x), embedding(x), atol=1e-5)


@pytest.mark.parametrize("embedding", [SINCOS, Identity(), Log1p()], ids=repr)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32], ids=str)
def test_floating_dtype_is_kept(embedding: Embedding, dtype: jnp.dtype) -> None:
    """A floating input sets the output dtype.

    Args:
      embedding: an embedding that takes floats.
      dtype: the input's dtype.
    """
    assert embedding(jnp.ones(3, dtype=dtype)).dtype == dtype


# --- SinCos -------------------------------------------------------------------


def test_sincos_wavelengths_are_twice_the_scales() -> None:
    """Half a wavelength is a scale, at both ends."""
    np.testing.assert_allclose(SINCOS.wavelengths[[0, -1]], [1.0, 400.0])


def test_sincos_min_scale_is_resolved_anywhere() -> None:
    """Inputs `min_scale` apart are opposite on the finest circle, wherever."""
    x = np.linspace(-100.0, 100.0, 1001)
    pair = [0, SINCOS.num_frequencies]
    a, b = SINCOS(x)[..., pair], SINCOS(x + SINCOS.min_scale)[..., pair]
    np.testing.assert_allclose(np.linalg.norm(a - b, axis=-1), 2.0)


def test_sincos_max_scale_is_unambiguous_and_no_further() -> None:
    """Distance on the coarsest circle grows up to `max_scale`, then shrinks."""
    pair = [SINCOS.num_frequencies - 1, -1]
    delta = np.linspace(0.0, 2.0 * SINCOS.max_scale, 201)
    out = SINCOS(delta)[..., pair]
    steps = np.diff(np.linalg.norm(out - out[0], axis=-1))
    assert np.all(steps[:100] > 0)
    assert np.all(steps[100:] < 0)


@pytest.mark.parametrize(
    ("min_scale", "max_scale", "num_frequencies"),
    [
        (0.0, 1.0, 4),
        (1.0, 1.0, 4),
        (2.0, 1.0, 4),
        (1.0, float("inf"), 4),
        (1.0, 2.0, 1),
    ],
)
def test_sincos_rejects_bad_configs(
    min_scale: float, max_scale: float, num_frequencies: int
) -> None:
    """Scales must be positive, finite and ordered, with both ends present.

    Args:
      min_scale: the smallest difference to resolve.
      max_scale: the largest difference to keep unambiguous.
      num_frequencies: how many wavelengths.
    """
    with pytest.raises(ValueError):
        SinCos(
            min_scale=min_scale, max_scale=max_scale, num_frequencies=num_frequencies
        )


# --- OneHot, Identity, Log1p --------------------------------------------------


def test_one_hot_zeros_out_of_range() -> None:
    """In-range classes are rows of the identity; the rest are zeros."""
    out = OneHot(num_classes=3)(np.array([0, 1, 2, -1, 3]))
    np.testing.assert_array_equal(out, np.eye(5, 3))


def test_one_hot_rejects_floats() -> None:
    """A float input is a caller's bug, not a class."""
    with pytest.raises(TypeError, match="integer"):
        OneHot(num_classes=3)(np.array([1.0]))


def test_identity_keeps_values() -> None:
    """The one feature is the value."""
    x = np.array([-1.5, 0.0, 2.0])
    np.testing.assert_array_equal(Identity()(x)[..., 0], x)


def test_log1p_is_log1p_and_odd() -> None:
    """`log1p(x / scale)` for positive `x`, mirrored for negative."""
    x = np.array([0.0, 0.1, 2.0, 1e6])
    embed = Log1p(scale=2.0)
    np.testing.assert_allclose(embed(x)[..., 0], np.log1p(x / 2.0))
    np.testing.assert_allclose(embed(-x), -embed(x))


@pytest.mark.parametrize("x", [-2.0, 0.0, 2.0])
def test_log1p_gradient(x: float) -> None:
    """The gradient is `1 / (scale + |x|)`, including at zero.

    Args:
      x: where to differentiate.
    """
    grad = jax.grad(lambda t: Log1p(scale=2.0)(t)[0])(jnp.asarray(x))
    np.testing.assert_allclose(grad, 1.0 / (2.0 + abs(x)), rtol=1e-6)


# --- harmonics ----------------------------------------------------------------


def test_harmonics_are_multiples_of_the_angle() -> None:
    """Feature k is sin, then cos, of k times the angle."""
    x = np.array([0.3, -2.0])
    want = [np.sin(x), np.sin(2 * x), np.cos(x), np.cos(2 * x)]
    got = Harmonics(num_frequencies=2)(x)
    np.testing.assert_allclose(got, np.stack(want, axis=-1), atol=1e-12)


def test_harmonics_ignore_whole_turns() -> None:
    """An angle and the same angle turns later embed alike."""
    x, embed = np.linspace(-np.pi, np.pi, 9), Harmonics(num_frequencies=4)
    np.testing.assert_allclose(embed(x + 4 * np.pi), embed(x), atol=1e-9)
