"""`jaxlit.parallelism`: the standard configs, and one written out."""

from collections.abc import Callable

import pytest

from jaxlit.common.nn.transformer.feature import Feature
from jaxlit.config import ExperimentConfig, LoopConfig
from jaxlit.distributed import Axis, Custom, Logical, MeshConfig, Replicated
from jaxlit.export import to_plain
from jaxlit.parallelism import (
    ParallelismConfig,
    data_parallel,
    fsdp,
    tensor_fsdp,
    tensor_parallel,
)


def _specs(abstract: object) -> object:
    """Stands in for a project's own placement.

    Args:
      abstract: the state's shapes.

    Returns:
      `abstract`.
    """
    return abstract


def test_default_is_data_parallel() -> None:
    """An experiment that names no parallelism replicates over every device."""
    config = ExperimentConfig(task=1, data=2, loop=LoopConfig(num_steps=1))
    assert config.parallelism == data_parallel() == ParallelismConfig()
    assert config.parallelism.mesh == MeshConfig()
    assert config.parallelism.sharding == Replicated()


@pytest.mark.parametrize(
    ("config", "mesh", "rules"),
    [
        (fsdp(), MeshConfig(data=1, fsdp=-1), {Feature.EMBED: Axis.FSDP}),
        (
            tensor_parallel(4),
            MeshConfig(data=-1, model=4),
            {Feature.HIDDEN: Axis.MODEL},
        ),
        (
            tensor_fsdp(4),
            MeshConfig(data=1, fsdp=-1, model=4),
            {Feature.HIDDEN: Axis.MODEL, Feature.EMBED: Axis.FSDP},
        ),
    ],
    ids=["fsdp", "tensor_parallel", "tensor_fsdp"],
)
def test_each_standard_config_has_the_axes_its_rules_use(
    config: ParallelismConfig, mesh: MeshConfig, rules: dict[Feature, Axis]
) -> None:
    """Every mesh axis a rule splits over has more than one device.

    Args:
      config: a standard config, `model=4` where it takes one.
      mesh: the mesh it must build.
      rules: logical dim -> mesh axis.
    """
    assert config.mesh == mesh
    assert isinstance(config.sharding, Logical)
    assert {r.logical: r.mesh for r in config.sharding.rules} == rules
    sizes = dict(zip((Axis.DATA, Axis.FSDP, Axis.MODEL), mesh.shape(8), strict=True))
    assert all(sizes[axis] > 1 for axis in rules.values())


@pytest.mark.parametrize("make", [tensor_parallel, tensor_fsdp])
def test_model_axis_must_be_positive(
    make: Callable[[int], ParallelismConfig],
) -> None:
    """A model axis of 0 devices is refused when the config is built.

    Args:
      make: `tensor_parallel` or `tensor_fsdp`.
    """
    with pytest.raises(ValueError, match="satisfied for value 0"):
        make(0)


def test_config_yaml_records_a_written_out_config() -> None:
    """A hand-written sharding is recorded with its function's dotted name."""
    plain = to_plain(ParallelismConfig(sharding=Custom(specs=_specs)))
    assert isinstance(plain, dict)
    assert plain["sharding"] == {
        "kind": "Custom",
        "specs": "jaxlit.parallelism_test._specs",
    }
