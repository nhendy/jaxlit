"""How to use the transformer library, start to finish, as a runnable test.

Agents move in straight lines on a plane. From a few observed steps of every
agent, the model predicts where each one goes next. Read top to bottom: name the
token grid, write the config, build the tokens, train.
"""

import enum

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from commmon.embedding import SinCos
from commmon.mlp import MLPConfig
from commmon.transformer.attention import (
    AttentionConfig,
    Causal,
    Nearest,
    RelativePose,
    Rotary,
    RotaryAxis,
)
from commmon.transformer.tokens import Coordinate, LocatedToken, Position
from commmon.transformer.transformer import (
    FeedForward,
    LayerConfig,
    SelfAttention,
    TransformerConfig,
)

N_SCENES, N_AGENTS, N_STEPS, D_MODEL = 16, 4, 5, 32


class Grid(enum.Enum):
    """Names for the token dims. They are yours; the library accepts any enum."""

    AGENT = enum.auto()
    STEP = enum.auto()


# Each agent looks back over its own steps. RoPE tells it how long ago each was.
OVER_TIME = SelfAttention(
    over=Grid.STEP,
    config=AttentionConfig(
        n_heads=2,
        head_dim=16,
        patterns=Causal(on=Coordinate.STEP),
        encodings=Rotary(
            axes=RotaryAxis(
                on=Coordinate.STEP,
                embedding=SinCos(min_scale=1, max_scale=20, num_frequencies=4),
            )
        ),
    ),
)

# At each step, an agent looks at its 3 nearest, seen from its own frame.
OVER_AGENTS = SelfAttention(
    over=Grid.AGENT,
    config=AttentionConfig(
        n_heads=2,
        head_dim=16,
        neighbors=Nearest(k=3),
        encodings=RelativePose(
            mlp=MLPConfig(hidden=(32,), norm="layer", activation="gelu")
        ),
    ),
)

CONFIG = TransformerConfig(
    d_model=D_MODEL,
    n_layers=1,
    axes=(Grid.AGENT, Grid.STEP),
    layer=LayerConfig(
        sublayers=(
            OVER_TIME,
            OVER_AGENTS,
            FeedForward(mlp=MLPConfig(hidden=(64,), norm="none", activation="gelu")),
        )
    ),
)


class NextStep(nn.Module):
    """Predicts each agent's next displacement, in its own frame."""

    # The transformer between the input projection and the output one.
    transformer: TransformerConfig

    @nn.compact
    def __call__(self, speed: jax.Array, pose: jax.Array, *, train: bool) -> jax.Array:
        """Embed the tokens, run the transformer, project.

        Args:
          speed: `(batch, n_agents, n_steps)` distance moved per step.
          pose: `(batch, n_agents, n_steps, 3)` x, y and heading.
          train: forwarded to the transformer.

        Returns:
          `(batch, n_agents, n_steps, 2)` displacement from each step to the next.
        """
        batch_agents_steps = speed.shape
        tokens = LocatedToken(
            feature=nn.Dense(self.transformer.d_model)(speed[..., None]),
            position=Position(
                pose=pose,
                step=jnp.broadcast_to(jnp.arange(speed.shape[-1]), batch_agents_steps),
            ),
            valid=jnp.ones(batch_agents_steps, bool),
        )
        out = self.transformer.make()(tokens, train=train)
        return nn.Dense(2)(out.feature)


def test_example_trains() -> None:
    """The model above learns to predict straight-line motion."""
    speed_key, start_key, heading_key, init_key = jax.random.split(jax.random.key(0), 4)
    tracks = (N_SCENES, N_AGENTS, 1)
    speed = jax.random.uniform(speed_key, tracks, minval=0.5, maxval=2.0)
    heading = jax.random.uniform(heading_key, tracks, maxval=2 * jnp.pi)
    start = jax.random.uniform(start_key, (*tracks, 2), maxval=20.0)
    direction = jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=-1)
    distance = speed * jnp.arange(N_STEPS)
    grid = (N_SCENES, N_AGENTS, N_STEPS)
    speed, heading = jnp.broadcast_to(speed, grid), jnp.broadcast_to(heading, grid)
    pose = jnp.concatenate(
        [start + distance[..., None] * direction, heading[..., None]], axis=-1
    )
    # In its own frame, an agent moves straight ahead.
    target = jnp.stack([speed, jnp.zeros(grid)], axis=-1)

    model = NextStep(transformer=CONFIG)
    params = model.init(init_key, speed, pose, train=False)
    tx = optax.adam(3e-3)

    def loss_fn(params: optax.Params) -> jax.Array:
        """Mean squared error of the predicted displacements.

        Args:
          params: the model's variables.

        Returns:
          The loss.
        """
        predicted = model.apply(params, speed, pose, train=True)
        return jnp.mean((predicted - target) ** 2)

    @jax.jit
    def step(
        params: optax.Params, opt_state: optax.OptState
    ) -> tuple[optax.Params, optax.OptState, jax.Array]:
        """One optimizer step.

        Args:
          params: the model's variables.
          opt_state: the optimizer's state.

        Returns:
          New variables, new optimizer state, and the loss before the step.
        """
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    opt_state = tx.init(params)
    first = loss_fn(params)
    for _ in range(100):
        params, opt_state, _ = step(params, opt_state)
    last = loss_fn(params)
    assert last < 0.05 * first, f"loss went from {first} to {last}"
