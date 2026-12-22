"""`jaxlit.cli`: picking a preset from the command line."""

import enum

import pytest
from absl import app, flags
from absl.testing import flagsaver

from jaxlit import cli
from jaxlit.config import ExperimentConfig, LoopConfig


class Preset(enum.Enum):
    """Two presets; values are the configs."""

    _value_: ExperimentConfig[LoopConfig, LoopConfig]

    SMALL = ExperimentConfig(
        task=LoopConfig(num_steps=1),
        data=LoopConfig(num_steps=1),
        loop=LoopConfig(num_steps=10),
    )
    BIG = ExperimentConfig(
        task=LoopConfig(num_steps=2),
        data=LoopConfig(num_steps=2),
        loop=LoopConfig(num_steps=1000),
    )


class NotConfigs(enum.Enum):
    """A preset enum whose values are not configs."""

    ONE = 1


def test_first_member_is_the_default() -> None:
    """No `--preset` picks the first member."""
    assert cli.preset_named(Preset, None) is Preset.SMALL


def test_preset_name_is_case_insensitive() -> None:
    """`--preset=big` and `--preset=BIG` both name `Preset.BIG`."""
    assert cli.preset_named(Preset, "big") is Preset.BIG
    assert cli.preset_named(Preset, "BIG") is Preset.BIG


def test_unknown_preset_lists_the_choices() -> None:
    """A typo is refused with the names that exist."""
    with pytest.raises(app.UsageError, match="not one of small, big"):
        cli.preset_named(Preset, "bigg")


@flagsaver.flagsaver(preset="big")
def test_config_from_flags_is_the_preset_unchanged() -> None:
    """The picked preset's config, exactly as the code wrote it."""
    assert cli.config_from_flags(Preset) == Preset.BIG.value


def test_the_command_line_cannot_change_a_config() -> None:
    """There is no `--set`: a different run is a different preset."""
    assert "preset" in flags.FLAGS
    assert "set" not in flags.FLAGS


def test_values_must_be_experiment_configs() -> None:
    """An enum of something else is refused, naming the member."""
    with pytest.raises(app.UsageError, match="NotConfigs.ONE is a int"):
        cli.config_from_flags(NotConfigs)


def test_importing_jaxlit_defines_no_flags() -> None:
    """`import jaxlit` leaves a program's flags alone; `jl.cli` adds them on use."""
    import subprocess
    import sys

    code = (
        "from absl import flags; import jaxlit as jl; "
        "assert 'preset' not in flags.FLAGS, 'flags at import'; "
        "jl.cli.main; assert 'preset' in flags.FLAGS"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
