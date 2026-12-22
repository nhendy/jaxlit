"""Pure functions over pytrees, such as params."""

import jax


def moving_average[TreeT](average: TreeT, new: TreeT, decay: float) -> TreeT:
    """One exponential-moving-average step: `decay * average + (1 - decay) * new`.

    For an EMA of the weights, call it in the train step on the updated params,
    so the task cannot run without it:
    `ema = moving_average(state.extra.ema, state.params, self.ema_decay)`.

    Args:
      average: the average so far; any pytree of arrays.
      new: the latest value; the same structure as `average`.
      decay: weight of the old average, in [0, 1).

    Returns:
      The updated average, the same structure as `average`.
    """
    return jax.tree.map(lambda a, x: decay * a + (1.0 - decay) * x, average, new)
