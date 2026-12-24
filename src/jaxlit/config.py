"""Configs shared by every task."""

import enum
from typing import Any

import attrs
from attrs import validators as v

from jaxlit.callbacks import Every, Trigger
from jaxlit.hooks import StepHook
from jaxlit.parallelism import ParallelismConfig


def _divisible_by_steps_per_call(
    instance: "LoopConfig", attribute: "attrs.Attribute[int]", value: int
) -> None:
    """attrs validator: `num_steps` must be a whole number of compiled calls.

    Args:
      instance: the `LoopConfig` being built; supplies `steps_per_call`.
      attribute: the field being validated; unused.
      value: the proposed `num_steps`.

    Raises:
      ValueError: if `value` is not a multiple of `instance.steps_per_call`.
    """
    if value % instance.steps_per_call:
        raise ValueError(
            f"num_steps={value} is not a multiple of "
            f"steps_per_call={instance.steps_per_call}"
        )


class InnerLoop(enum.Enum):
    """How the `steps_per_call` steps of one compiled call are strung together.

    SCAN compiles the step once (`lax.scan`); compile time is flat in K. Prefer
    it, except for conv nets on XLA:CPU, where a convolution inside a while
    loop runs ~40x slower than outside one (measured on M5, jax 0.11).

    UNROLL inlines K copies of the step; compile time grows with K, runtime
    matches a plain jitted step.
    """

    SCAN = enum.auto()
    UNROLL = enum.auto()


@attrs.frozen(kw_only=True)
class LoopConfig:
    """How the training loop runs: step budget, steps per compiled call, seed.

    `num_steps` must be a multiple of `steps_per_call`.
    """

    # Train steps per compiled call. Defined first: the num_steps validator reads it.
    # Train steps per compiled call. Defined first: the num_steps validator reads it.
    steps_per_call: int = attrs.field(default=1, validator=v.gt(0))
    # Total train steps; a multiple of `steps_per_call`.
    num_steps: int = attrs.field(validator=[v.gt(0), _divisible_by_steps_per_call])
    # Seeds `task.init`.
    seed: int = attrs.field(default=0, validator=v.ge(0))
    # How the steps of one compiled call are strung together.
    inner_loop: InnerLoop = InnerLoop.SCAN


@attrs.frozen(kw_only=True)
class Triggers:
    """When `jaxlit.run.run` logs, evaluates and checkpoints; None turns one off."""

    # Train metrics and throughput (`LogMetrics`).
    log: Trigger | None = Every(n=100)
    # Every eval set of `Data.eval` (`Evaluate`).
    eval: Trigger | None = Every(n=1000, and_at_end=True)
    # The full state, to `<workdir>/ckpt` (`Checkpoint`); a rerun resumes from it.
    # `n` bounds the steps a crash can lose.
    checkpoint: Trigger | None = Every(n=1000, and_at_end=True)
    # Newest checkpoints to keep; older ones are deleted. None keeps them all.
    keep_checkpoints: int | None = attrs.field(default=3, validator=v.optional(v.gt(0)))


@attrs.frozen(kw_only=True)
class ExperimentConfig[TaskT, DataT]:
    """One run: what to learn (the task), from what (the data), and how to run it.

    Each part answers one question and knows nothing of the others:

        task         what is computed: model, loss, optimizer, the state's contents
        data         where batches come from
        loop         how long, in what steps, from what seed
        triggers     when to log, evaluate and checkpoint
        parallelism  where it runs: the device mesh, and the state's sharding
        hooks        optional transforms compiled into every step

    A setting goes with the part whose results depend on it. Parallelism
    changes only speed and memory, so it is not the task's; an average of the weights
    that the task evaluates is the task's own step logic, not a hook.

    Task and data are separate settings classes; this is the only place that
    joins them. `DataT` is a `jaxlit.data.Data` of the task's batch type.

    The workdir is not part of it: one config runs in many workdirs, and the
    command line names the directory (`--workdir`).
    """

    # The task; its fields are its settings, including its optimizer.
    task: TaskT
    # Where batches come from: a `jaxlit.data.Data`; includes the batch size.
    data: DataT
    # Step budget, steps per compiled call, seed.
    loop: LoopConfig
    # When to log, evaluate and checkpoint.
    triggers: Triggers = Triggers()
    # The device mesh and the state's sharding on it; the default is data
    # parallelism over every device (`jaxlit.parallelism`).
    parallelism: ParallelismConfig = ParallelismConfig()
    # Applied after each train step, in order. Only hooks the task runs
    # correctly without: guards, checks, projections.
    hooks: tuple[StepHook[Any, Any], ...] = ()
