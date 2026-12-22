"""The command line: `main`, and every flag jaxlit defines, only here.

A project's whole entry point is one call, given its presets -- an enum whose
member values are `ExperimentConfig`s:

    # src/my_project/__main__.py
    if __name__ == "__main__":
        jl.cli.main(Preset)

    python -m my_project --preset=tiny --workdir=runs/a --set=loop.num_steps=200

`--preset` names a member (any case; default: the first), `--set` overrides
one field of its config (`jaxlit.overrides`), and `--workdir` is where the run
lives. `main` joins the multi-host job, applies `--shape_checks`, and calls
`jaxlit.run.run`.

Library modules never define flags: importing jaxlit must not add flags to a
user's program. Entry points that wire things themselves read the flags
through the `*_from_flags` functions.

Joining a multi-host job:

    # one host, all local GPUs: nothing to pass
    python -m examples.mnist.main --workdir=...
    # SLURM / GKE / Cloud TPU: JAX reads the cluster from the environment
    python -m examples.mnist.main --workdir=... --cluster_auto
    # anything else: every process gets the same address and count
    python -m examples.mnist.main --workdir=... \\
        --coordinator=host0:1234 --num_processes=4 --process_id=$RANK
    # fake two hosts on this machine (run both)
    XLA_FLAGS=--xla_force_host_platform_device_count=2 python -m examples.mnist.main \
        --workdir=... --coordinator=localhost:1234 --num_processes=2 \
        --process_id=0 --cpu_collectives=gloo

Logging to Weights & Biases (needs the `wandb` extra):

    python -m examples.mnist.main --workdir=... --wandb_project=jaxlit
    python -m examples.mnist.main --workdir=... --wandb_project=jaxlit --wandb_mode=offline
"""

import enum
import pathlib
from collections.abc import Sequence
from typing import Any, cast

from absl import app, flags

from jaxlit import distributed, overrides
from jaxlit.common.shapes.checks import set_shape_checks
from jaxlit.config import ExperimentConfig
from jaxlit.distributed import (
    ClusterAuto,
    Coordinator,
    CpuCollectives,
    Launch,
    SingleProcess,
)
from jaxlit.hooks import StepHook
from jaxlit.run import CallbackFactory, run
from jaxlit.tracking import Mode, Wandb

_CLUSTER_AUTO = flags.DEFINE_bool(
    "cluster_auto", False, "Join a cluster JAX can detect (SLURM, GKE, TPU)."
)
_COORDINATOR = flags.DEFINE_string(
    "coordinator", None, "host:port of process 0, for an explicit multi-host job."
)
_NUM_PROCESSES = flags.DEFINE_integer("num_processes", None, "Processes in the job.")
_PROCESS_ID = flags.DEFINE_integer("process_id", None, "This process's index.")
_CPU_COLLECTIVES = flags.DEFINE_enum_class(
    "cpu_collectives",
    None,
    CpuCollectives,
    "Cross-process collectives on CPU; only for faking multi-host on one machine.",
)


_SHAPE_CHECKS = flags.DEFINE_bool(
    "shape_checks",
    False,
    "Run eincheck's runtime shape checks. Off by default for throughput: ingest "
    "already validated every record, and the per-example re-checks were ~80% of "
    "the input pipeline's CPU. Turn on when changing schemas or transforms.",
)


def shape_checks_from_flags() -> bool:
    """Apply --shape_checks to this process.

    Returns:
      The flag's value, for the data pipeline to apply in its worker processes
      too (see `jaxlit.av.transforms.ShapeChecks`).
    """
    set_shape_checks(_SHAPE_CHECKS.value)
    return _SHAPE_CHECKS.value


def launch_from_flags() -> Launch:
    """How this process joins the job, from the launch flags.

    --coordinator wins over --cluster_auto; with neither, the job is this one
    process.

    Returns:
      A `Coordinator`, `ClusterAuto` or `SingleProcess`.

    Raises:
      flags.ValidationError: if --coordinator is given without --num_processes
        and --process_id.
    """
    if _COORDINATOR.value is not None:
        if _NUM_PROCESSES.value is None or _PROCESS_ID.value is None:
            raise flags.ValidationError(
                "--coordinator needs --num_processes and --process_id"
            )
        return Coordinator(
            address=_COORDINATOR.value,
            num_processes=_NUM_PROCESSES.value,
            process_id=_PROCESS_ID.value,
            cpu_collectives=_CPU_COLLECTIVES.value,
        )
    if _CLUSTER_AUTO.value:
        return ClusterAuto()
    return SingleProcess()


# --- Weights & Biases ---------------------------------------------------------

_WANDB_PROJECT = flags.DEFINE_string(
    "wandb_project", None, "Log to this W&B project. Unset: no W&B."
)
_WANDB_ENTITY = flags.DEFINE_string("wandb_entity", None, "W&B team or user.")
_WANDB_GROUP = flags.DEFINE_string("wandb_group", None, "W&B group, e.g. a sweep name.")
_WANDB_TAGS = flags.DEFINE_list("wandb_tags", [], "W&B tags.")
_WANDB_MODE = flags.DEFINE_enum_class("wandb_mode", Mode.ONLINE, Mode, "W&B mode.")


def wandb_from_flags() -> Wandb | None:
    """W&B options from the `--wandb_*` flags.

    Returns:
      The options, or None if `--wandb_project` is unset.
    """
    if _WANDB_PROJECT.value is None:
        return None
    tags: Sequence[str] = _WANDB_TAGS.value
    return Wandb(
        project=_WANDB_PROJECT.value,
        entity=_WANDB_ENTITY.value,
        group=_WANDB_GROUP.value,
        tags=tuple(tags),
        mode=_WANDB_MODE.value,
    )


# --- main ---------------------------------------------------------------------

_PRESET = flags.DEFINE_string(
    "preset", None, "The preset to run, by member name (any case). Default: the first."
)
_WORKDIR = flags.DEFINE_string(
    "workdir", None, "Logs, checkpoints and config.yaml; a rerun resumes here."
)
_SET = flags.DEFINE_multi_string(
    "set", [], "Override one config field, e.g. --set=loop.num_steps=2000. Repeatable."
)


def preset_named[PresetT: enum.Enum](
    presets: type[PresetT], name: str | None
) -> PresetT:
    """The member of `presets` called `name`, in any case; the first if None.

    Args:
      presets: the project's preset enum.
      name: the `--preset` value.

    Returns:
      The member.

    Raises:
      app.UsageError: if no member has that name.
    """
    members = list(presets)
    if not members:
        raise app.UsageError(f"{presets.__name__} has no presets")
    if name is None:
        return members[0]
    for member in members:
        if member.name.lower() == name.lower():
            return member
    names = ", ".join(m.name.lower() for m in members)
    raise app.UsageError(f"--preset={name}: not one of {names}")


def config_from_flags(presets: type[enum.Enum]) -> ExperimentConfig[Any, Any]:
    """The `--preset` member's config with every `--set` applied.

    Args:
      presets: the project's preset enum; each value an `ExperimentConfig`.

    Returns:
      The config to run.

    Raises:
      app.UsageError: if the preset is unknown, its value is not an
        `ExperimentConfig`, or an override does not apply.
    """
    member = preset_named(presets, _PRESET.value)
    config = member.value
    if not isinstance(config, ExperimentConfig):
        raise app.UsageError(
            f"{presets.__name__}.{member.name} is a {type(config).__name__}, "
            "not an ExperimentConfig"
        )
    try:
        return overrides.apply(cast(ExperimentConfig[Any, Any], config), _SET.value)
    except ValueError as e:
        raise app.UsageError(str(e)) from e


def main(
    presets: type[enum.Enum],
    *,
    callbacks: CallbackFactory[Any, Any, Any, Any] | None = None,
    hooks: Sequence[StepHook[Any, Any]] = (),
) -> None:
    """Run the preset the command line picks; a project's whole entry point.

    Parses flags (through `absl.app`), joins the multi-host job, applies
    `--shape_checks`, builds the config from `--preset` and `--set`, and calls
    `jaxlit.run.run` in `--workdir`, logging to W&B if `--wandb_project` is set.

    Args:
      presets: an enum whose member values are `ExperimentConfig`s.
      callbacks: extra callbacks, as `jaxlit.run.run` takes them.
      hooks: pure post-step transforms, as `jaxlit.run.run` takes them.
    """

    def _main(argv: list[str]) -> None:
        """Run from the parsed flags.

        Args:
          argv: positional arguments left after flag parsing; must be none.

        Raises:
          app.UsageError: on stray arguments, a missing `--workdir`, or a bad
            `--preset` / `--set`.
        """
        if len(argv) > 1:
            raise app.UsageError(f"unexpected arguments: {argv[1:]}")
        if _WORKDIR.value is None:
            raise app.UsageError("--workdir is required")
        distributed.initialize(launch_from_flags())
        shape_checks_from_flags()
        run(
            config_from_flags(presets),
            workdir=pathlib.Path(_WORKDIR.value),
            callbacks=callbacks,
            hooks=hooks,
            wandb=wandb_from_flags(),
        )

    app.run(_main)
