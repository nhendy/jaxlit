"""How an experiment uses the devices: the mesh, and the state's layout on it.

A layout never changes what is computed, only where it runs, so it belongs to
the experiment, not the task: the same task trains replicated on a laptop and
tensor-parallel on a pod. `ExperimentConfig.parallel` holds one.

Anything with a `mesh` and a `sharding` is a layout (`Parallelism`). Two ship
here:

    ParallelConfig(mesh=..., sharding=...)  any mesh, any `StateSharding`
    NamedLayout(layout=Layout.TENSOR)       four standard layouts, for models
                                            whose weights carry `Feature` labels

A project with its own layout writes a small frozen attrs class whose fields
are its settings and whose two properties compute the mesh and the sharding;
`config.yaml` then records it by its name and fields:

    @attrs.frozen(kw_only=True)
    class EnvsOverData:
        mesh: MeshConfig = MeshConfig()

        @property
        def sharding(self) -> StateSharding[PpoState]:
            return Custom(specs=env_specs)

`NamedLayout` on 8 devices with `model_parallel=2`:

    layout        mesh             per-device weights
    DATA          data=8           all of them
    FSDP          fsdp=8           1/8, gathered per layer
    TENSOR        data=4 model=2   1/2 of every block
    TENSOR_FSDP   fsdp=4 model=2   1/8

TENSOR is Megatron's split: HIDDEN on the model axis makes each block's first
matmul column-parallel and its second row-parallel, so the hidden activations
stay on their device and a block costs one all-reduce. The batch is split over
data and fsdp in every layout.
"""

import enum
from typing import Any, Protocol

import attrs
from attrs import validators as v

from jaxlit.common.nn.transformer.feature import Feature
from jaxlit.distributed import (
    Axis,
    Logical,
    MeshConfig,
    Replicated,
    Rule,
    StateSharding,
)


class Parallelism(Protocol):
    """A layout: the device mesh, and how the state is placed on it.

    Any class with these two properties is one; there is no base class.
    """

    @property
    def mesh(self) -> MeshConfig:
        """The mesh's shape over every device of the job.

        Returns:
          The mesh config.
        """
        ...

    @property
    def sharding(self) -> StateSharding[Any]:
        """How the train state is placed on the mesh.

        Returns:
          The strategy.
        """
        ...


@attrs.frozen(kw_only=True)
class ParallelConfig:
    """Any mesh with any sharding strategy; the default is plain data parallelism."""

    # The mesh's shape; the default puts every device on the data axis.
    mesh: MeshConfig = MeshConfig()
    # Where the state lives on it; the default copies it to every device.
    sharding: StateSharding[Any] = Replicated()


class Layout(enum.Enum):
    """The standard layouts of `NamedLayout`; see the module docstring."""

    DATA = enum.auto()
    FSDP = enum.auto()
    TENSOR = enum.auto()
    TENSOR_FSDP = enum.auto()


@attrs.frozen(kw_only=True)
class NamedLayout:
    """One of four standard layouts, by name, with its mesh built to match.

    For models whose weight dims carry `Feature` labels
    (`jaxlit.common.nn.partitioning.partitioned`), as the transformer here does.
    Unlabelled weights stay replicated in every layout.
    """

    # Which layout.
    layout: Layout = Layout.DATA
    # Devices that split each block's weights, in the TENSOR layouts.
    model_parallel: int = attrs.field(default=2, validator=v.gt(0))

    @property
    def mesh(self) -> MeshConfig:
        """The mesh this layout needs; -1 sizes an axis to the remaining devices.

        Returns:
          The mesh config.
        """
        match self.layout:
            case Layout.DATA:
                return MeshConfig()
            case Layout.FSDP:
                return MeshConfig(data=1, fsdp=-1)
            case Layout.TENSOR:
                return MeshConfig(data=-1, model=self.model_parallel)
            case Layout.TENSOR_FSDP:
                return MeshConfig(data=1, fsdp=-1, model=self.model_parallel)

    @property
    def sharding(self) -> StateSharding[Any]:
        """Rules placing `Feature` dims on the mesh; `Replicated` for DATA.

        Returns:
          The strategy.
        """
        embed = Rule(logical=Feature.EMBED, mesh=Axis.FSDP)
        hidden = Rule(logical=Feature.HIDDEN, mesh=Axis.MODEL)
        match self.layout:
            case Layout.DATA:
                return Replicated()
            case Layout.FSDP:
                return Logical(rules=(embed,))
            case Layout.TENSOR:
                return Logical(rules=(hidden,))
            case Layout.TENSOR_FSDP:
                return Logical(rules=(hidden, embed))
