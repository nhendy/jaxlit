"""Core-rank specs: what data classes accept, and that lifting equals looping."""

import dataclasses
from types import ModuleType
from typing import Any

import attrs
import eincheck
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from jaxlit.common.shapes import batched
from jaxlit.common.shapes.array_module import xnp_for
from jaxlit.common.shapes.batched import NumpyMode

BATCHES = [(), (3,), (2, 3)]
A, T = 5, 7


# --- example data classes and functions ---------------------------------------


@batched.data(position="a t 2", valid="a t")
@struct.dataclass
class Agents:
    """Tracks of `a` agents over `t` steps."""

    position: Any
    """(x, y)."""
    valid: Any
    """Bool."""


@batched.data(agents="$", ego="", weight="a")
@struct.dataclass
class Scene:
    """Agents, which one is the ego, and an optional weight for each."""

    agents: Agents
    """The tracks."""
    ego: Any
    """Index into `a`."""
    weight: Any = None
    """Per agent, or None."""
    name: str = struct.field(pytree_node=False, default="av2")
    """Static."""


@batched.lift("$, a 2 -> $", numpy=NumpyMode.LOOP)
def recenter(scene: Scene, offset: Any) -> Scene:
    """Put the ego's last position at the origin, then shift each agent.

    Args:
      scene: one scene.
      offset: `(a, 2)` shift.

    Returns:
      The moved scene.
    """
    origin = scene.agents.position[scene.ego, -1]
    position = scene.agents.position - origin + offset[:, None]
    return dataclasses.replace(
        scene, agents=dataclasses.replace(scene.agents, position=position)
    )


@batched.lift("k f 2, f 2 -> f 2, ", numpy=NumpyMode.LOOP)
def closest_mode(modes: Any, target: Any) -> tuple[Any, Any]:
    """The mode nearest the target, and its index.

    Args:
      modes: `(k, f, 2)` candidates.
      target: `(f, 2)` truth.

    Returns:
      `(f, 2)` best candidate and its index.
    """
    xnp = xnp_for(modes, target)
    best = xnp.argmin(xnp.linalg.norm(modes - target, axis=-1).mean(axis=-1))
    return modes[best], best


def make_scene(xnp: ModuleType, batch: tuple[int, ...]) -> Scene:
    """Random scenes.

    Args:
      xnp: the arrays' module.
      batch: leading dims.

    Returns:
      A scene with those leading dims.
    """
    rng = np.random.default_rng(0)
    return Scene(
        agents=Agents(
            position=xnp.asarray(rng.normal(size=(*batch, A, T, 2)), xnp.float32),
            valid=xnp.ones((*batch, A, T), bool),
        ),
        ego=xnp.asarray(rng.integers(A, size=batch)),
    )


# --- data ---------------------------------------------------------------------


@pytest.mark.parametrize("batch", BATCHES, ids=str)
def test_data_takes_any_batch_dims(batch: tuple[int, ...]) -> None:
    """The class names only core dims; the rest is its batch shape.

    Args:
      batch: leading dims.
    """
    assert batched.batch_shape(make_scene(np, batch)) == batch


def test_batch_shape_skips_none_fields() -> None:
    """A missing first field does not read as "no batch"."""
    assert batched.batch_shape(Agents(position=None, valid=np.ones((3, A, T)))) == (3,)


def test_nested_fields_share_batch_and_core_dims() -> None:
    """A nested class must agree with its parent on both."""
    agents = make_scene(np, (3,)).agents
    with pytest.raises(ValueError, match="batch"):
        Scene(agents=agents, ego=np.zeros(2, int))
    with pytest.raises(ValueError, match="a=5"):
        Scene(agents=agents, ego=np.zeros(3, int), weight=np.ones((3, A + 1)))


@pytest.mark.parametrize(
    ("specs", "match"),
    [
        ({"position": "a t 2"}, "valid"),
        ({"position": "a t 2", "valid": "a t", "oops": "a"}, "oops"),
        ({"position": "*n 2", "valid": "a"}, "variadic"),
        ({"position": "batch 2", "valid": "a"}, "reserved"),
        ({"position": "...", "valid": "a"}, "pytree_node"),
    ],
    ids=["missing", "unknown", "variadic", "reserved", "whole"],
)
def test_data_rejects_bad_specs(specs: dict[str, str], match: str) -> None:
    """Mistakes surface when the class is defined.

    Args:
      specs: the bad specs.
      match: expected in the error.
    """

    @struct.dataclass
    class Tracks:
        """Two array fields."""

        position: Any
        """An array."""
        valid: Any
        """An array."""

    with pytest.raises(ValueError, match=match):
        batched.data(specs)(Tracks)


# --- check --------------------------------------------------------------------


@pytest.mark.parametrize("batch", BATCHES, ids=str)
def test_check_runs_the_body_once_on_full_arrays(batch: tuple[int, ...]) -> None:
    """`check` only checks: the body sees the batch dims.

    Args:
      batch: leading dims.
    """
    seen: list[tuple[int, ...]] = []

    @batched.check("t 2 -> t")
    def norm(x: np.ndarray) -> np.ndarray:
        """Vector lengths.

        Args:
          x: `(*n, t, 2)` vectors.

        Returns:
          `(*n, t)` lengths.
        """
        seen.append(x.shape)
        return np.linalg.norm(x, axis=-1)

    assert norm(np.ones((*batch, T, 2))).shape == (*batch, T)
    assert seen == [(*batch, T, 2)]


def test_check_catches_a_body_that_mixes_up_batch_dims() -> None:
    """Reducing axis 0 is right for one example, wrong for a batch."""
    total = batched.check("t 2 -> 2")(lambda x: x.sum(axis=0))
    assert total(np.ones((T, 2))).shape == (2,)
    with pytest.raises(ValueError, match="batch"):
        total(np.ones((3, T, 2)))


# --- stacked data classes: `t $` ----------------------------------------------


@batched.data(left="m $", right="k $", score="m k")
@struct.dataclass
class Pairing:
    """`m` groups of agents against `k` others: one class at two lengths."""

    left: Agents
    """`m` of them."""
    right: Agents
    """`k` of them."""
    score: Any
    """One per pair."""


@pytest.mark.parametrize("batch", BATCHES, ids=str)
def test_stacked_data_fields_have_their_own_length(batch: tuple[int, ...]) -> None:
    """`m $` and `k $` differ in length, and share batch and nested core dims.

    Args:
      batch: leading dims.
    """

    def build(left: int, right: int, agents: int = A) -> Pairing:
        """A pairing with a `(2, 4)` score.

        Args:
          left: length of `left`.
          right: length of `right`.
          agents: the right side's `a`.

        Returns:
          The pairing.
        """
        a, b = (
            Agents(
                position=np.ones((*batch, n, m, T, 2)), valid=np.ones((*batch, n, m, T))
            )
            for n, m in ((left, A), (right, agents))
        )
        return Pairing(left=a, right=b, score=np.ones((*batch, 2, 4)))

    assert batched.batch_shape(build(2, 4)) == batch
    with pytest.raises(ValueError, match=r"right\.position"):
        build(2, 3)
    with pytest.raises(ValueError, match=r"right\.position"):
        build(2, 4, agents=A + 1)


@pytest.mark.parametrize("decorator", [batched.lift, batched.check])
def test_functions_take_and_return_stacked_data(decorator: Any) -> None:
    """Arguments and outputs may be stacks; absent fields are skipped.

    Args:
      decorator: `lift` or `check`.
    """
    stack = Agents(position=None, valid=jnp.ones((3, 2, A, T)))
    keep = decorator("m $, k $ -> m $")(lambda x, y: x)
    other = Agents(position=None, valid=jnp.ones((3, 4, A, T)))
    assert keep(stack, other).valid.shape == (3, 2, A, T)
    swap = decorator("m $, k $ -> m $")(lambda x, y: y)
    with pytest.raises(ValueError, match=r"output 0\.valid"):
        swap(stack, other)


def test_stacked_field_needs_its_class_as_annotation() -> None:
    """Without it the nested specs are unknown when the class is defined."""

    @struct.dataclass
    class Untyped:
        """One field."""

        agents: Any
        """Not annotated with `Agents`."""

    with pytest.raises(ValueError, match="annotated"):
        batched.data(agents="t $")(Untyped)


# --- lift: equals looping -----------------------------------------------------


@pytest.mark.parametrize("batch", BATCHES, ids=str)
@pytest.mark.parametrize("xnp", [np, jnp], ids=["numpy", "jax"])
def test_lift_equals_calling_per_example(
    xnp: ModuleType, batch: tuple[int, ...]
) -> None:
    """Every example of the output is the body's answer for that example.

    Args:
      xnp: the inputs' module.
      batch: leading dims.
    """
    scene = make_scene(xnp, batch)
    offset = xnp.asarray(np.random.default_rng(1).normal(size=(*batch, A, 2)))
    out = recenter(scene, offset)

    assert batched.batch_shape(out) == batch
    assert isinstance(out.agents.position, jax.Array) == (xnp is jnp)
    assert out.name == scene.name
    for i in np.ndindex(batch):
        one = jax.tree.map(lambda x, i=i: x[i], scene)
        expected = recenter.__wrapped__(one, offset[i])  # ty: ignore[missing-attribute]
        np.testing.assert_allclose(
            out.agents.position[i], expected.agents.position, rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("xnp", [np, jnp], ids=["numpy", "jax"])
def test_lift_multiple_outputs(xnp: ModuleType) -> None:
    """Each output gets the batch dims, scalars included.

    Args:
      xnp: the inputs' module.
    """
    modes = xnp.asarray(np.random.default_rng(0).normal(size=(2, 3, 6, T, 2)))
    best = np.array([[0, 1, 2], [3, 4, 5]])
    target = xnp.asarray(
        np.take_along_axis(np.asarray(modes), best[..., None, None, None], 2)[:, :, 0]
    )
    position, index = closest_mode(modes, target)
    np.testing.assert_array_equal(index, best)
    np.testing.assert_array_equal(position, target)


def test_lift_shares_unbatched_arguments() -> None:
    """One offset for every scene equals that offset repeated."""
    scene, offset = make_scene(jnp, (2, 3)), jnp.arange(A * 2.0).reshape(A, 2)
    shared = recenter(scene, offset)
    repeated = recenter(scene, jnp.broadcast_to(offset, (2, 3, A, 2)))
    np.testing.assert_array_equal(shared.agents.position, repeated.agents.position)


@pytest.mark.parametrize(
    ("scenes", "offsets"),
    [
        ((2, 3), (2, 1)),
        ((2, 3), (1, 3)),
        ((2, 3), (1, 1)),
        ((2, 1), (1, 3)),
        ((2, 1), (2, 3)),
        ((1, 1), (1, 1)),
    ],
    ids=str,
)
@pytest.mark.parametrize("xnp", [np, jnp], ids=["numpy", "jax"])
def test_lift_broadcasts_size_one_batch_dims(
    xnp: ModuleType, scenes: tuple[int, ...], offsets: tuple[int, ...]
) -> None:
    """Stretching a size-1 dim equals repeating the argument by hand.

    Args:
      xnp: the inputs' module.
      scenes: batch dims of the data class.
      offsets: batch dims of the array.
    """
    batch = np.broadcast_shapes(scenes, offsets)
    scene = make_scene(xnp, scenes)
    offset = xnp.asarray(np.random.default_rng(1).normal(size=(*offsets, A, 2)))
    repeated = jax.tree.map(
        lambda x: xnp.broadcast_to(x, (*batch, *x.shape[len(batch) :])), scene
    )
    out = recenter(scene, offset)
    want = recenter(repeated, xnp.broadcast_to(offset, (*batch, A, 2)))
    assert batched.batch_shape(out) == batch
    np.testing.assert_allclose(
        out.agents.position, want.agents.position, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("decorator", [batched.lift, batched.check])
def test_missing_batch_dims_are_not_guessed(decorator: Any) -> None:
    """`(3,)` against `(3, 3)` is ambiguous, so it must be spelled out.

    Args:
      decorator: `lift` or `check`.
    """
    scale = decorator("2,  -> 2")(lambda x, s: x * s[..., None])
    with pytest.raises(ValueError, match="add the missing ones as 1"):
        scale(jnp.ones((3, 3, 2)), jnp.ones(3))


def test_check_broadcasts_and_requires_the_full_batch() -> None:
    """One angle per agent rotates its whole track; a lost dim is caught."""
    points, angle = np.ones((A, T, 2)), np.ones((A, 1))
    scale = batched.check("2,  -> 2")(lambda x, s: x * s[..., None])
    assert scale(points, angle).shape == (A, T, 2)
    forgets = batched.check("2,  -> 2")(lambda x, s: x[:, :1] * s[..., None])
    with pytest.raises(ValueError, match="output 0"):
        forgets(points, angle)


def test_lift_shares_an_unbatched_data_class() -> None:
    """A data class can be the shared argument."""
    out = recenter(make_scene(jnp, ()), jnp.ones((3, A, 2)))
    assert batched.batch_shape(out) == (3,)


def test_lift_method_with_keyword_only_argument() -> None:
    """`self` is `...`; keyword-only arguments pass through; names work."""

    @attrs.frozen
    class Scale:
        """Multiplies."""

        # The factor.
        factor: float

        @batched.lift("..., t -> t")
        def __call__(self, x: jax.Array, *, flip: bool) -> jax.Array:
            """Scale, and negate if asked.

            Args:
              x: `(t,)` values.
              flip: whether to negate.

            Returns:
              `(t,)` scaled values.
            """
            return x * (-self.factor if flip else self.factor)

    out = Scale(2.0)(x=jnp.ones((3, T)), flip=True)
    np.testing.assert_array_equal(out, np.full((3, T), -2.0))


# --- lift: errors -------------------------------------------------------------


@pytest.mark.parametrize(
    ("offset_shape", "match"),
    [((3, A + 1, 2), "a=5"), ((2, A, 2), "equal or 1")],
    ids=["core", "batch"],
)
def test_lift_rejects_mismatched_inputs(
    offset_shape: tuple[int, ...], match: str
) -> None:
    """Core dims and batch dims are both compared across arguments.

    Args:
      offset_shape: an offset that does not fit three scenes of `A` agents.
      match: expected in the error.
    """
    with pytest.raises(ValueError, match=match):
        recenter(make_scene(jnp, (3,)), jnp.ones(offset_shape))


def test_lift_checks_shared_arguments_core_dims() -> None:
    """A shared argument's core dims must fit the batched ones."""
    with pytest.raises(ValueError, match="a="):
        recenter(make_scene(jnp, (3,)), jnp.ones((A + 1, 2)))


def test_lift_checks_outputs() -> None:
    """A body that returns the wrong core shape is caught."""
    with pytest.raises(ValueError, match="output 0"):
        batched.lift("t 2 -> t")(lambda x: x)(jnp.ones((3, T, 2)))


@pytest.mark.parametrize(
    "signature", ["t 2", "t 2, t -> t", "*n 2 -> t"], ids=["no-arrow", "count", "star"]
)
def test_lift_rejects_bad_signatures(signature: str) -> None:
    """Mistakes surface when the function is defined.

    Args:
      signature: the bad signature.
    """
    with pytest.raises(ValueError):
        batched.lift(signature)(lambda x: x)


def test_lift_refuses_to_repeat_a_prng_key() -> None:
    """One key per example, unless declared `...`."""

    def noise(x: jax.Array, key: jax.Array) -> jax.Array:
        """Add noise.

        Args:
          x: `(t,)` values.
          key: PRNG key.

        Returns:
          `(t,)` noisy values.
        """
        return x + jax.random.normal(key, x.shape)

    x, key = jnp.zeros((2, T)), jax.random.key(0)
    per_example = batched.lift("t,  -> t")(noise)
    with pytest.raises(ValueError, match="same noise"):
        per_example(x, key)
    with pytest.raises(ValueError, match="same noise"):
        per_example(x, key[None])
    split = per_example(x, jax.random.split(key, 2))
    assert not np.allclose(split[0], split[1])
    shared = batched.lift("t, ... -> t")(noise)(x, key)
    np.testing.assert_array_equal(shared[0], shared[1])


# --- lift: numpy or jax -------------------------------------------------------


def test_numpy_batch_must_opt_in_to_the_loop() -> None:
    """The default refuses a numpy batch, but not a single numpy example."""
    total = batched.lift("t -> ")(lambda x: x.sum())
    assert total(np.ones(T)) == T
    with pytest.raises(TypeError, match="NumpyMode.LOOP"):
        total(np.ones((3, T)))


@pytest.mark.parametrize(
    ("x", "y", "mode", "calls"),
    [
        (np.ones((6, T)), np.ones(T), NumpyMode.LOOP, 6),
        (np.ones((6, T)), np.ones(T), NumpyMode.VMAP, 1),
        (np.ones((6, T)), jnp.ones(T), NumpyMode.LOOP, 1),
        (jnp.ones((6, T)), np.ones(T), NumpyMode.LOOP, 1),
    ],
    ids=["numpy-loop", "numpy-vmap", "shared-jax", "batched-jax"],
)
def test_backend_choice(x: Any, y: Any, mode: NumpyMode, calls: int) -> None:
    """Any jax argument means `vmap`: one call of the body, jax out.

    Args:
      x: batched argument.
      y: shared argument.
      mode: what to do with numpy.
      calls: how often the body should run.
    """
    seen: list[tuple[int, ...]] = []

    @batched.lift("t, t -> t", numpy=mode)
    def add(x: Any, y: Any) -> Any:
        """Add.

        Args:
          x: `(t,)` values.
          y: `(t,)` values.

        Returns:
          `(t,)` sums.
        """
        seen.append(x.shape)
        return x + y

    out = add(x, y)
    assert out.shape == (6, T)
    assert isinstance(out, jax.Array) == (calls == 1)
    assert seen == [(T,)] * calls  # core rank either way


def test_vmap_mode_allows_closing_over_a_tracer() -> None:
    """`lift` cannot see a closed-over tracer; VMAP says it may be there."""

    def scaled(s: jax.Array) -> jax.Array:
        """Scale a numpy batch by a traced value.

        Args:
          s: scalar.

        Returns:
          `(3,)` scaled sums.
        """
        total = batched.lift("t -> ", numpy=NumpyMode.VMAP)(lambda x: x.sum() * s)
        return total(np.ones((3, T)))

    np.testing.assert_array_equal(jax.jit(scaled)(2.0), np.full(3, 2.0 * T))


def test_empty_batches() -> None:
    """`vmap` knows the output shape of an empty batch; a loop cannot."""
    assert batched.batch_shape(recenter(make_scene(jnp, (0,)), jnp.ones((A, 2)))) == (
        0,
    )
    with pytest.raises(ValueError, match="empty batch"):
        recenter(make_scene(np, (0,)), np.ones((A, 2)))


# --- lift: inside jax transforms ----------------------------------------------


def test_lift_under_jax_transforms() -> None:
    """jit, vmap, scan and eval_shape all give the plain call's answer."""
    scene, offset = make_scene(jnp, (2, 3)), jnp.ones((A, 2))
    want = recenter(scene, offset).agents.position

    jitted = jax.jit(recenter)(scene, offset)
    np.testing.assert_allclose(jitted.agents.position, want, rtol=1e-5, atol=1e-6)
    mapped = jax.vmap(recenter, in_axes=(0, None))(scene, offset)
    np.testing.assert_allclose(mapped.agents.position, want, rtol=1e-5, atol=1e-6)
    _, scanned = jax.lax.scan(lambda c, s: (c, recenter(s, offset)), 0, scene)
    np.testing.assert_allclose(scanned.agents.position, want, rtol=1e-5, atol=1e-6)
    assert jax.eval_shape(recenter, scene, offset).agents.position.shape == want.shape


def test_lift_gradient() -> None:
    """The gradient flows to a shared argument from every example."""
    square = batched.lift("t, t -> ")(lambda x, w: ((x * w) ** 2).sum())
    x, w = jnp.arange(6.0).reshape(3, 2), jnp.array([1.0, 2.0])
    grad = jax.grad(lambda w: square(x, w).sum())(w)
    np.testing.assert_allclose(grad, 2 * w * (x**2).sum(axis=0))


def test_lift_works_with_checks_disabled() -> None:
    """Batching reads shapes itself; it does not depend on eincheck running."""
    scene, offset = make_scene(jnp, (3,)), jnp.ones((A, 2))
    want = recenter(scene, offset).agents.position
    with eincheck.disable_checks():
        np.testing.assert_array_equal(recenter(scene, offset).agents.position, want)


def test_lifted_reduction_is_per_example() -> None:
    """A documented trap: the mean of masked means is not the masked mean."""

    def masked_mean(x: jax.Array, mask: jax.Array) -> jax.Array:
        """Mean where `mask`.

        Args:
          x: values.
          mask: bool, same shape.

        Returns:
          Scalar mean.
        """
        return jnp.where(mask, x, 0.0).sum() / mask.sum()

    x = jnp.array([[1.0, 1.0, 1.0, 1.0], [5.0, 0.0, 0.0, 0.0]])
    mask = jnp.array([[True, True, True, True], [True, False, False, False]])
    np.testing.assert_allclose(masked_mean(x, mask), 9.0 / 5.0)
    per_example = batched.lift("t, t -> ")(masked_mean)(x, mask)
    np.testing.assert_allclose(per_example, [1.0, 5.0])
