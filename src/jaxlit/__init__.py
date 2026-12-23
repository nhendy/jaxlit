"""jaxlit: a typed, Lightning-style training framework for JAX.

    import jaxlit as jl

A project writes its task (what to learn: subclass `jl.SupervisedTask`, or
`jl.Task` for full control) and its data (where batches come from: any class
with `train` and `eval`, a `jl.Data`), joins them in `jl.ExperimentConfig`s
listed in a preset enum, and calls `jl.cli.main(Preset)`. Everything a project touches is exported here.

`jl.cli` is imported on first use: it defines the command-line flags, and
`import jaxlit` alone must not add flags to a program.
"""

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

from jaxlit import common, parallelism, testing
from jaxlit.callbacks import (
    AtEnd,
    Callback,
    Checkpoint,
    Control,
    DataProgress,
    EarlyStop,
    Evaluate,
    Every,
    LogMetrics,
    StepEvent,
    StopOnSignal,
    Trigger,
    evaluate,
)
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.data import Data
from jaxlit.distributed import (
    Custom,
    Fsdp,
    Logical,
    MeshConfig,
    Partitioner,
    Replicated,
    Rule,
    Shard,
)
from jaxlit.hooks import EmaHook, NanGuardHook, StepHook
from jaxlit.loop import fit
from jaxlit.metrics import Metrics
from jaxlit.model import LinenModel, Model
from jaxlit.optim import AdamW, Constant, LinearDecay, OptimConfig, Sgd, WarmupCosine
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import Interrupted, RunContext, run
from jaxlit.state import TrainState
from jaxlit.supervised import SupervisedTask
from jaxlit.task import Task
from jaxlit.types import HostOrDeviceArray, NoBatch, NoExtra, PRNGKey, Variables
from jaxlit.writers import MetricWriter

__all__ = [
    "AdamW",
    "AtEnd",
    "Callback",
    "Checkpoint",
    "Constant",
    "Control",
    "Custom",
    "Data",
    "DataProgress",
    "EarlyStop",
    "EmaHook",
    "Evaluate",
    "Every",
    "ExperimentConfig",
    "Fsdp",
    "HostOrDeviceArray",
    "Interrupted",
    "LinearDecay",
    "LinenModel",
    "LogMetrics",
    "Logical",
    "LoopConfig",
    "MeshConfig",
    "MetricWriter",
    "Metrics",
    "Model",
    "NanGuardHook",
    "NoBatch",
    "NoExtra",
    "OptimConfig",
    "PRNGKey",
    "ParallelismConfig",
    "Partitioner",
    "Replicated",
    "Rule",
    "RunContext",
    "Sgd",
    "Shard",
    "StepEvent",
    "StepHook",
    "StopOnSignal",
    "SupervisedTask",
    "Task",
    "TrainState",
    "Trigger",
    "Triggers",
    "Variables",
    "WarmupCosine",
    "cli",
    "common",
    "evaluate",
    "fit",
    "parallelism",
    "run",
    "testing",
]

if TYPE_CHECKING:
    from jaxlit import cli


def __getattr__(name: str) -> ModuleType:
    """Import `jaxlit.cli` when `jl.cli` is first used.

    Args:
      name: the attribute looked up on the package.

    Returns:
      The `jaxlit.cli` module.

    Raises:
      AttributeError: for any other missing name.
    """
    if name == "cli":
        return importlib.import_module("jaxlit.cli")
    raise AttributeError(f"module 'jaxlit' has no attribute {name!r}")
