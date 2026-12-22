"""Turning a task's train step into the program the loop actually runs.

The loop calls one compiled function per iteration, which runs `steps_per_call`
train steps under `lax.scan`. Host round-trips are paid once per K steps, and a
task that makes its own data on device (`NoBatch`) trains for K steps as a
single XLA program -- for RL, environment simulation included.
"""

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxlit import metrics as metrics_lib
from jaxlit.config import InnerLoop
from jaxlit.distributed import Partitioner
from jaxlit.hooks import StepHook, with_hooks
from jaxlit.metrics import Metrics
from jaxlit.state import Stepped
from jaxlit.task import Task
from jaxlit.types import jit


def stack[BatchT](batches: Sequence[BatchT]) -> BatchT:
    """K batches -> one batch with a leading axis of K, on host.

    The result has the same *type* as each input, with every leaf one rank
    higher; that is what `lax.scan` slices back apart.

    Args:
      batches: K batches with identical structure and leaf shapes.

    Returns:
      One batch of NumPy leaves, each `(K, *leaf_shape)`.
    """
    return jax.tree.map(lambda *xs: np.stack(xs), *batches)


def compile_train[StateT: Stepped, BatchT, MetricsT: Metrics](
    task: Task[StateT, BatchT, MetricsT, Any],
    *,
    steps_per_call: int,
    hooks: Sequence[StepHook[StateT, MetricsT]] = (),
    inner_loop: InnerLoop = InnerLoop.SCAN,
    partitioner: Partitioner,
    state_shardings: Any,
) -> Callable[[StateT, BatchT], tuple[StateT, MetricsT]]:
    """`(state, stacked batches) -> (state, metrics merged over the K steps)`, jitted.

    The state keeps `state_shardings` across the call (and its input buffers
    are donated, so the old state's memory is reused); stacked batches are
    split over the data axes; metrics come back replicated, so every process
    can read them.

    Args:
      task: supplies `train_step`.
      steps_per_call: K, the train steps per call.
      hooks: post-step transforms composed into each step, in order.
      inner_loop: `lax.scan` over the K steps, or K unrolled copies.
      partitioner: the device mesh.
      state_shardings: the state's sharding tree, for input and output.

    Returns:
      The compiled multi-step function. Its batch argument has a leading axis
      of K (see `stack`).

    Raises:
      ValueError: if `steps_per_call < 1`.
    """
    if steps_per_call < 1:
        raise ValueError(f"steps_per_call must be >= 1, got {steps_per_call}")
    step = with_hooks(task.train_step, hooks)

    def scanned(state: StateT, batches: BatchT) -> tuple[StateT, MetricsT]:
        """K steps under `lax.scan`, compiled once.

        Args:
          state: the state before the first step.
          batches: K stacked batches.

        Returns:
          `(state, metrics)`: the state after K steps, metrics merged over them.
        """
        state, stacked = jax.lax.scan(step, state, batches, length=steps_per_call)
        return state, metrics_lib.reduce_stacked(stacked)

    def unrolled(state: StateT, batches: BatchT) -> tuple[StateT, MetricsT]:
        """K inlined copies of the step.

        Args:
          state: the state before the first step.
          batches: K stacked batches.

        Returns:
          `(state, metrics)`: the state after K steps, metrics merged over them.
        """
        outs: list[MetricsT] = []
        for i in range(steps_per_call):
            state, m = step(state, jax.tree.map(lambda x, i=i: x[i], batches))
            outs.append(m)
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *outs)
        return state, metrics_lib.reduce_stacked(stacked)

    match inner_loop:
        case InnerLoop.SCAN:
            many = scanned
        case InnerLoop.UNROLL:
            many = unrolled

    return jit(
        many,
        in_shardings=(state_shardings, partitioner.batch_sharding(leading=1)),
        out_shardings=(state_shardings, partitioner.replicated),
        donate_argnums=(0,),
    )
