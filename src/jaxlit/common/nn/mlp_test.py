import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.testing.fixtures import parameterized_fixture

BATCH, FEATURES = 8, 5


@parameterized_fixture
def mlp_config() -> dict[str, MLPConfig]:
    """Every norm x activation combination of a small MLP.

    Returns:
      Configs by `norm-activation` name.
    """
    return {
        f"{norm}-{activation}": MLPConfig(
            hidden=(3, 4), norm=norm, activation=activation
        )
        for norm in ("batch", "layer", "none")
        for activation in ("relu", "gelu", "linear")
    }


@pytest.mark.parametrize("train", [False, True])
def test_mlp_is_elementwise(mlp_config: MLPConfig, train: bool) -> None:
    """Each output row depends only on the input row it came from.

    Dense, LayerNorm and the activations all act along the feature axis, so the
    batch axis is only ever mapped over: running the whole batch at once must
    agree with running each row on its own.

    Args:
      mlp_config: the MLP under test.
      train: whether to apply in train mode.
    """
    if train and mlp_config.norm == "batch":
        # BatchNorm normalizes with statistics taken across the batch, so in
        # train mode it couples rows by design. Only its running-average path
        # (train=False) is elementwise.
        pytest.skip("BatchNorm mixes the batch in train mode")

    model = mlp_config.make(2)
    x = jax.random.normal(jax.random.key(0), (BATCH, FEATURES))
    variables = model.init(jax.random.key(1), x, train=train)

    batched = model.apply(variables, x, train=train)
    one_at_a_time = jnp.concatenate(
        [model.apply(variables, x[i : i + 1], train=train) for i in range(BATCH)]  # ty: ignore[invalid-argument-type]
    )

    np.testing.assert_allclose(batched, one_at_a_time, rtol=1e-6, atol=1e-6)  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize("hidden", [(), (3,), (3, 4)], ids=str)
def test_output_dim_comes_from_make(hidden: tuple[int, ...]) -> None:
    """One config serves any output size; without hidden layers it is linear.

    Args:
      hidden: the hidden layers.
    """
    config = MLPConfig(hidden=hidden, norm="layer", activation="relu")
    for output_dim in (1, 7):
        out, variables = config.make(output_dim).init_with_output(
            jax.random.key(0), jnp.ones((BATCH, FEATURES)), train=False
        )
        assert out.shape == (BATCH, output_dim)
        layers = [k for k in variables["params"] if k.startswith("Dense")]
        assert len(layers) == len(hidden) + 1


if __name__ == "__main__":
    # `uv run python -m jaxlit.common.nn.mlp_test [pytest args]` runs just this file.
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
