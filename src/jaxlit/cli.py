"""Every command-line flag jaxlit defines, and only here.

Library modules never define flags: importing jaxlit must not add flags to a
user's program. Entry points import this module and read the flags through
the `*_from_flags` functions.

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

from collections.abc import Sequence

from absl import flags

from jaxlit.distributed import (
    ClusterAuto,
    Coordinator,
    CpuCollectives,
    Launch,
    SingleProcess,
)
from jaxlit.shapes.checks import set_shape_checks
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
