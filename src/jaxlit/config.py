"""Configs shared by every task."""

import enum
import pathlib

import attrs
from attrs import validators as v

from jaxlit.distributed import MeshConfig
from jaxlit.optim import OptimConfig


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
    """How the training loop runs: step budget, steps per compiled call, seed, mesh.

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
    # Over every device in the job; the default is pure data parallelism.
    mesh: MeshConfig = MeshConfig()


@attrs.frozen(kw_only=True)
class ExperimentConfig[TaskConfigT]:
    """One run: the task's own config plus the parts every task shares."""

    # The task's own config; builds the task.
    task: TaskConfigT
    # Loop settings shared by every task.
    loop: LoopConfig
    # Optimizer; built with `optim.make()` and handed to the task.
    optim: OptimConfig
    # Logs, checkpoints and exported config go here.
    workdir: pathlib.Path = attrs.field(converter=pathlib.Path)
