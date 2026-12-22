"""`assert_overfits`: the first test every task should have.

A task that cannot drive one fixed batch to near-perfect metrics has a bug in
its model, loss or metrics -- found in seconds on CPU, before a real run wastes
hours. It needs no data class: give it one batch.

    def test_overfits():
        assert_overfits(MyTask(), make_batch(), steps=100, metric="loss", at_most=1e-3)
"""

import itertools
from typing import Any

from jaxlit.callbacks import evaluate
from jaxlit.config import LoopConfig
from jaxlit.loop import fit
from jaxlit.metrics import Metrics
from jaxlit.task import Task


def assert_overfits[BatchT](
    task: Task[Any, BatchT, Any, Metrics],
    batch: BatchT,
    *,
    steps: int,
    metric: str,
    at_least: float | None = None,
    at_most: float | None = None,
    steps_per_call: int = 10,
) -> float:
    """Train `task` on `batch` alone for `steps`; check `metric` on that batch.

    Args:
      task: the task.
      batch: one batch, small enough to memorize: a few dozen examples.
      steps: train steps; a multiple of `steps_per_call`.
      metric: the eval metric field to check, e.g. `"accuracy"` or `"loss"`.
      at_least: the metric must reach at least this.
      at_most: the metric must fall to at most this.
      steps_per_call: train steps per compiled call.

    Returns:
      The metric's value after training.

    Raises:
      ValueError: if neither bound is given.
      AssertionError: if the metric misses a bound.
    """
    if at_least is None and at_most is None:
        raise ValueError("give at_least or at_most")
    state = fit(
        task,
        config=LoopConfig(num_steps=steps, steps_per_call=steps_per_call),
        train=itertools.repeat(batch),
    )
    value = float(getattr(evaluate(task, state, [batch]), metric).compute())
    if at_least is not None:
        assert value >= at_least, f"{metric}={value} < {at_least}"
    if at_most is not None:
        assert value <= at_most, f"{metric}={value} > {at_most}"
    return value
