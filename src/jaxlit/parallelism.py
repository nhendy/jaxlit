"""Where a run executes: the device mesh, and how the train state sits on it.

    ParallelismConfig(mesh=MeshConfig(...), sharding=<a StateSharding>)

It changes only speed and memory, never what is computed, so it belongs to the
experiment (`ExperimentConfig.parallelism`), not the task: the same task trains
on one GPU or tensor-parallel on eight.

Four standard configs, for models whose weights carry `Feature` labels (the
transformer here does; unlabelled weights stay replicated). On 8 devices,
`model=2`:

    data_parallel()        mesh data=8          Replicated                    all weights per device
    fsdp()                 mesh fsdp=8          EMBED -> fsdp                 1/8, gathered per layer
    tensor_parallel(2)     mesh data=4 model=2  HIDDEN -> model               1/2 of each block
    tensor_fsdp(2)         mesh fsdp=4 model=2  HIDDEN -> model, EMBED -> fsdp 1/8

Tensor parallelism is Megatron's split: HIDDEN on the model axis makes each
block's first matmul column-parallel and its second row-parallel, so a block
costs one all-reduce. The batch is split over data and fsdp in every config.
Anything else is a `ParallelismConfig` written out, e.g. an RL state whose env
batch is split: `ParallelismConfig(sharding=Custom(specs=env_specs))`.
"""

from typing import Any

import attrs

from jaxlit.common.nn.transformer.feature import Feature
from jaxlit.distributed import (
    Axis,
    Logical,
    MeshConfig,
    Replicated,
    Rule,
    StateSharding,
)

_EMBED_ON_FSDP = Rule(logical=Feature.EMBED, mesh=Axis.FSDP)
_HIDDEN_ON_MODEL = Rule(logical=Feature.HIDDEN, mesh=Axis.MODEL)


@attrs.frozen(kw_only=True)
class ParallelismConfig:
    """The device mesh, and how the train state is placed on it.

    The default is data parallelism: every device on the data axis, each with a
    full copy of the state.
    """

    # The mesh's shape over every device of the job.
    mesh: MeshConfig = MeshConfig()
    # Where each array of the state lives on the mesh.
    sharding: StateSharding[Any] = Replicated()


def data_parallel() -> ParallelismConfig:
    """Every device on the data axis, each with every weight.

    Returns:
      The config.
    """
    return ParallelismConfig()


def fsdp() -> ParallelismConfig:
    """Every device on the FSDP axis; `Feature.EMBED` weight dims split over it.

    Returns:
      The config.
    """
    return ParallelismConfig(
        mesh=MeshConfig(data=1, fsdp=-1), sharding=Logical(rules=(_EMBED_ON_FSDP,))
    )


def tensor_parallel(model: int) -> ParallelismConfig:
    """`model` devices split each block's `Feature.HIDDEN` dims; data over the rest.

    Args:
      model: size of the model axis.

    Returns:
      The config.

    Raises:
      ValueError: if `model` is not positive (`MeshConfig` checks it).
    """
    return ParallelismConfig(
        mesh=MeshConfig(data=-1, model=model),
        sharding=Logical(rules=(_HIDDEN_ON_MODEL,)),
    )


def tensor_fsdp(model: int) -> ParallelismConfig:
    """`tensor_parallel`, with FSDP over the rest instead of data parallelism.

    Args:
      model: size of the model axis.

    Returns:
      The config.

    Raises:
      ValueError: if `model` is not positive (`MeshConfig` checks it).
    """
    return ParallelismConfig(
        mesh=MeshConfig(data=1, fsdp=-1, model=model),
        sharding=Logical(rules=(_HIDDEN_ON_MODEL, _EMBED_ON_FSDP)),
    )
