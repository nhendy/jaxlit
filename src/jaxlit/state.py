"""The default train state. Tasks may use their own; nothing in `core` requires this."""

import dataclasses
from typing import Protocol, Self, cast

import jax
import jax.numpy as jnp
import optax
from flax import struct

from jaxlit.types import PRNGKey


class Stepped(Protocol):
    """A training state the loop can resume: it counts its own `train_step` calls.

    `TrainState` is one. A custom state only needs a `step` field (or property).
    """

    @property
    def step(self) -> jax.Array:
        """Number of `train_step` calls so far; a scalar int.

        Returns:
          The count; the loop resumes from it.
        """
        ...


@struct.dataclass
class TrainState[ParamsT, ExtraT]:
    """Everything a train step reads and writes.

    `step` counts `train_step` calls, which is what the loop resumes from. For
    most tasks that is one optimizer update; a task doing several updates per
    step (PPO) uses `update_params` for the inner ones and `advance` once.
    """

    # Number of `train_step` calls so far; int32 scalar.
    step: jax.Array
    # Trained parameters.
    params: ParamsT
    # Optimizer state for `params`.
    opt_state: optax.OptState
    # Key the train steps split from with `next_rng`.
    rng: PRNGKey
    # Task-specific state that is not trained: EMA params, env state, ...
    extra: ExtraT

    @classmethod
    def create(
        cls,
        *,
        params: ParamsT,
        tx: optax.GradientTransformation,
        rng: PRNGKey,
        extra: ExtraT,
    ) -> Self:
        """A step-0 state with freshly initialized optimizer state.

        Args:
          params: initial parameters.
          tx: the optimizer; its `init` builds `opt_state`.
          rng: key the train steps draw from via `next_rng`.
          extra: task-specific untrained state.

        Returns:
          The new state, with `step` an int32 zero.
        """
        return cls(
            step=jnp.zeros((), jnp.int32),
            params=params,
            opt_state=tx.init(cast(optax.Params, params)),
            rng=rng,
            extra=extra,
        )

    def update_params(self, tx: optax.GradientTransformation, grads: ParamsT) -> Self:
        """One optimizer update, without counting a step.

        Args:
          tx: the optimizer that built `opt_state`.
          grads: gradients, structured like `params`.

        Returns:
          The state with updated `params` and `opt_state`; `step` unchanged.
        """
        # Any pytree is a valid optax tree; optax's annotation just can't say so.
        params = cast(optax.Params, self.params)
        updates, opt_state = tx.update(
            cast(optax.Updates, grads), self.opt_state, params
        )
        new_params = cast(ParamsT, optax.apply_updates(params, updates))
        return dataclasses.replace(self, params=new_params, opt_state=opt_state)

    def advance(self) -> Self:
        """Count one `train_step`.

        Returns:
          The state with `step` incremented by one.
        """
        return dataclasses.replace(self, step=self.step + 1)

    def apply_gradients(self, tx: optax.GradientTransformation, grads: ParamsT) -> Self:
        """One optimizer update and one step: the usual train step.

        Args:
          tx: the optimizer that built `opt_state`.
          grads: gradients, structured like `params`.

        Returns:
          The state after `update_params`, with `step` incremented.
        """
        return self.update_params(tx, grads).advance()

    def next_rng(self) -> tuple[Self, PRNGKey]:
        """Split off a fresh key, threading the rest through the state.

        Returns:
          `(state, key)`: the state holding the advanced key, and a key to use now.
        """
        rng, key = jax.random.split(self.rng)
        return dataclasses.replace(self, rng=rng), key
