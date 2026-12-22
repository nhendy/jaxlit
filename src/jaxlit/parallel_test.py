"""Layouts: the built-in ones, and a project's own through the protocol."""

from typing import Any

import attrs
import pytest

from jaxlit.common.nn.transformer.feature import Feature
from jaxlit.config import ExperimentConfig, LoopConfig
from jaxlit.distributed import (
    Axis,
    Custom,
    Logical,
    MeshConfig,
    Replicated,
    StateSharding,
)
from jaxlit.export import to_plain
from jaxlit.parallel import Layout, NamedLayout, ParallelConfig


def _specs(abstract: Any) -> Any:
    """Every leaf replicated; stands in for a project's own placement.

    Args:
      abstract: the state's shapes.

    Returns:
      Specs shaped like `abstract`.
    """
    return abstract


@attrs.frozen(kw_only=True)
class OwnLayout:
    """A project's layout: settings as fields, mesh and sharding computed."""

    # Devices on the FSDP axis.
    fsdp: int = 1

    @property
    def mesh(self) -> MeshConfig:
        """FSDP over `fsdp` devices, data over the rest.

        Returns:
          The mesh config.
        """
        return MeshConfig(fsdp=self.fsdp)

    @property
    def sharding(self) -> StateSharding[Any]:
        """Hand-written specs, as a project with an unusual state would write.

        Returns:
          The strategy.
        """
        return Custom(specs=_specs)


def _experiment(parallel: Any) -> ExperimentConfig[LoopConfig, LoopConfig]:
    """An experiment whose task and data are stand-ins; only the layout matters.

    Args:
      parallel: the layout.

    Returns:
      The config.
    """
    return ExperimentConfig(
        task=LoopConfig(num_steps=1),
        data=LoopConfig(num_steps=1),
        loop=LoopConfig(num_steps=1),
        parallel=parallel,
    )


def test_default_is_data_parallel_and_replicated() -> None:
    """With no layout given, every device is on the data axis and holds a copy."""
    parallel = _experiment(ParallelConfig()).parallel
    assert parallel.mesh == MeshConfig()
    assert parallel.sharding == Replicated()
    assert ExperimentConfig(task=1, data=2, loop=LoopConfig(num_steps=1)).parallel == (
        ParallelConfig()
    )


@pytest.mark.parametrize(
    ("layout", "mesh", "rules"),
    [
        (Layout.DATA, MeshConfig(), None),
        (Layout.FSDP, MeshConfig(data=1, fsdp=-1), {Feature.EMBED: Axis.FSDP}),
        (Layout.TENSOR, MeshConfig(data=-1, model=4), {Feature.HIDDEN: Axis.MODEL}),
        (
            Layout.TENSOR_FSDP,
            MeshConfig(data=1, fsdp=-1, model=4),
            {Feature.HIDDEN: Axis.MODEL, Feature.EMBED: Axis.FSDP},
        ),
    ],
)
def test_named_layout_builds_the_mesh_its_rules_need(
    layout: Layout, mesh: MeshConfig, rules: dict[Feature, Axis] | None
) -> None:
    """Each named layout's mesh has every axis its rules place weights on.

    Args:
      layout: the layout.
      mesh: the mesh it must build, with `model_parallel=4`.
      rules: logical dim -> mesh axis; None for replicated.
    """
    named = NamedLayout(layout=layout, model_parallel=4)
    assert named.mesh == mesh
    if rules is None:
        assert named.sharding == Replicated()
        return
    sharding = named.sharding
    assert isinstance(sharding, Logical)
    assert {r.logical: r.mesh for r in sharding.rules} == rules
    sizes = dict(zip((Axis.DATA, Axis.FSDP, Axis.MODEL), mesh.shape(8), strict=True))
    assert all(sizes[axis] > 1 for axis in rules.values())


def test_named_layout_rejects_a_bad_model_parallel() -> None:
    """`model_parallel` must be positive."""
    with pytest.raises(ValueError, match="model_parallel"):
        NamedLayout(model_parallel=0)


def test_config_yaml_records_a_layout_by_name_and_fields() -> None:
    """A project's layout is recorded as data, functions by their dotted name."""
    plain = to_plain(_experiment(OwnLayout(fsdp=2)))
    assert isinstance(plain, dict)
    assert plain["parallel"] == {"kind": "OwnLayout", "fsdp": 2}
    custom = to_plain(ParallelConfig(sharding=Custom(specs=_specs)))
    assert isinstance(custom, dict)
    assert custom["sharding"] == {
        "kind": "Custom",
        "specs": "jaxlit.parallel_test._specs",
    }
