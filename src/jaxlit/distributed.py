"""Multi-device and multi-host training: meshes, shardings, global batches.

The model is JAX's multi-controller SPMD: one process per host, every process
runs the same program, and arrays are *global* -- each process holds only the
shards on its own devices. `jit` with `NamedSharding`s does the rest: XLA
inserts the gradient all-reduce and the metric reductions, so a task's
`train_step` -- written as if for one device, with means over the whole batch --
is already a data-parallel step. No task code mentions devices.

What does need care lives here and in `jaxlit.loop`:

* **Batches.** Each process loads only its slice of every global batch, and
  `Partitioner.to_global` stitches the slices into one sharded array.
* **Eval.** Every eval batch is a collective, so every process must run the
  same number of them at the same shape, or the run hangs. `eval_batches` pads
  short batches with masked-out rows and runs empty, fully masked ones on
  processes that ran out early. The mask reaches `Task.eval_step`, so metrics
  still count every real example exactly once.
* **Control.** A loop that stops on one host and not another deadlocks.
  `host_any`/`host_all` turn per-host decisions into global ones.
* **Side effects.** Files are written by the primary process only
  (`is_primary`); checkpoints are written by all, since orbax coordinates them.
  That needs one disk under every process: `require_shared` fails at startup
  without it, where the first checkpoint would hang. `primary_first` lets one
  process download a file the others then read.

How the processes get started is not jaxlit's business. A launcher (a shell, a
RunPod cluster, SLURM, Ray) starts one program per host and each joins with
`initialize`, usually through the flags of `jaxlit.cli`; `examples/launch` has
two launchers to copy.
"""

import contextlib
import enum
import math
import pathlib
import secrets
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from typing import Any, cast

import attrs
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from attrs import validators as v
from flax import struct
from jax.experimental import multihost_utils
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from jaxlit.types import HostOrDeviceArray, PRNGKey

# --- Launch ------------------------------------------------------------------


class CpuCollectives(enum.Enum):
    """Cross-process collectives on CPU. Needed only to fake multi-host on CPU."""

    GLOO = "gloo"
    MPI = "mpi"


@attrs.frozen(kw_only=True)
class SingleProcess:
    """One process driving all local devices. Nothing to initialize."""


@attrs.frozen(kw_only=True)
class ClusterAuto:
    """Let JAX read the cluster from the environment (SLURM, GKE, Cloud TPU, MPI)."""


@attrs.frozen(kw_only=True)
class Coordinator:
    """Explicit rendezvous: every process is given the same address and count."""

    # `host:port` of process 0.
    address: str
    # Processes in the job.
    num_processes: int = attrs.field(validator=v.gt(0))
    # This process's index, in `[0, num_processes)`.
    process_id: int = attrs.field(validator=v.ge(0))
    # Collectives backend on CPU; only for faking multi-host.
    cpu_collectives: CpuCollectives | None = None

    @process_id.validator
    def _in_range(self, attribute: "attrs.Attribute[int]", value: int) -> None:
        """attrs validator: `process_id` must be below `num_processes`.

        Args:
          attribute: the field being validated; unused.
          value: the proposed `process_id`.

        Raises:
          ValueError: if `value >= num_processes`.
        """
        if value >= self.num_processes:
            raise ValueError(
                f"process_id={value} outside [0, num_processes={self.num_processes})"
            )


type Launch = SingleProcess | ClusterAuto | Coordinator


def initialize(launch: Launch) -> None:
    """Join the job. Call once, first thing in `main`, before touching devices.

    Args:
      launch: how to find the other processes; `SingleProcess` does nothing.
    """
    match launch:
        case SingleProcess():
            return
        case ClusterAuto():
            jax.distributed.initialize()
        case Coordinator():
            if launch.cpu_collectives is not None:
                jax.config.update(
                    "jax_cpu_collectives_implementation", launch.cpu_collectives.value
                )
            jax.distributed.initialize(
                coordinator_address=launch.address,
                num_processes=launch.num_processes,
                process_id=launch.process_id,
            )


@attrs.frozen(kw_only=True)
class Shard:
    """Which slice of the data this process reads: rows `index::count`.

    Slice the *shuffled* stream, not the dataset, and the global batches hold
    the same examples however many processes there are:

        ds.shuffle(seed=seed).repeat()[shard.index :: shard.count]
          .batch(shard.local_size(batch_size))
    """

    # This reader's slice.
    index: int = attrs.field(validator=v.ge(0))
    # Number of slices.
    count: int = attrs.field(validator=v.gt(0))

    @classmethod
    def current(cls) -> "Shard":
        """One slice per process -- what every pipeline defaults to.

        Returns:
          `Shard(index=process_index, count=process_count)`.
        """
        return cls(index=jax.process_index(), count=jax.process_count())

    def local_size(self, batch_size: int) -> int:
        """This slice's rows of a global batch.

        Batch sizes in configs are global, so that a preset trains the same way
        on any number of devices; a data class divides them here.

        Args:
          batch_size: examples in one global batch, over all processes.

        Returns:
          `batch_size / count`.

        Raises:
          ValueError: if `batch_size` is not a positive multiple of `count`.
        """
        if batch_size < 1 or batch_size % self.count:
            raise ValueError(
                f"global batch_size={batch_size} does not split evenly over "
                f"{self.count} processes"
            )
        return batch_size // self.count


def is_primary() -> bool:
    """Whether this is the process that writes logs, configs and single-copy files.

    Returns:
      True on process 0.
    """
    return jax.process_index() == 0


def host_any(value: bool) -> bool:
    """True on every process if `value` is True on any. Free when single-process.

    A collective: every process must call it, in the same order.

    Args:
      value: this process's vote.

    Returns:
      The logical OR of every process's `value`.
    """
    if jax.process_count() == 1:
        return value
    gathered = multihost_utils.process_allgather(np.asarray(value))
    return bool(np.any(gathered))


def host_all(value: bool) -> bool:
    """True on every process if `value` is True on all of them.

    A collective: every process must call it, in the same order.

    Args:
      value: this process's vote.

    Returns:
      The logical AND of every process's `value`.
    """
    return not host_any(not value)


def host_max(value: int) -> int:
    """The largest `value` over all processes. Free when single-process.

    A collective: every process must call it, in the same order.

    Args:
      value: this process's value.

    Returns:
      The maximum, the same on every process.
    """
    if jax.process_count() == 1:
        return value
    return int(np.max(multihost_utils.process_allgather(np.asarray(value))))


@contextlib.contextmanager
def primary_first() -> Generator[None]:
    """Run the body on process 0, then on the others. Free when single-process.

    For work whose result the others can reuse, such as a download: process 0
    fetches the file, and the rest find it there (or, on a disk of their own,
    fetch their own copy).

        with primary_first():
            path = download(directory)

    A collective: every process must enter it, in the same order.

    Yields:
      Once, when it is this process's turn.

    Raises:
      RuntimeError: on the other processes, if the body failed on process 0.
    """
    if not is_primary():
        if host_any(False):
            raise RuntimeError("process 0 failed in primary_first; see its log")
        yield
        return
    try:
        yield
    except BaseException:
        host_any(True)
        raise
    host_any(False)


def require_shared(directory: pathlib.Path, *, timeout: float = 30.0) -> None:
    """Fail now if `directory` is not one directory that every process sees.

    Process 0 writes a random token there and the others look for it. Without
    this, a job whose hosts have separate disks trains until its first
    checkpoint and then hangs. Free when single-process.

    A collective: every process must call it.

    Args:
      directory: the directory to check; created if missing.
      timeout: seconds to wait for a network disk to show the file.

    Raises:
      RuntimeError: on every process, if any of them cannot see the token.
    """
    if jax.process_count() == 1:
        return
    directory.mkdir(parents=True, exist_ok=True)
    token = int(
        multihost_utils.broadcast_one_to_all(np.asarray(secrets.randbelow(2**31)))
    )
    probe = directory / f".shared-{token}"
    if is_primary():
        probe.touch()
    host_any(False)  # the others look only once it is written
    deadline = time.monotonic() + timeout
    while not (seen := probe.exists()) and time.monotonic() < deadline:
        time.sleep(0.5)
    everywhere = host_all(seen)
    if is_primary():
        probe.unlink()
    if not everywhere:
        raise RuntimeError(
            f"{directory} is not shared by all {jax.process_count()} processes. "
            "They write one checkpoint together, so the workdir must be on a disk "
            "every host mounts, such as a network volume."
        )


# --- Mesh --------------------------------------------------------------------


class Axis(enum.Enum):
    """Mesh axes. Values are the names JAX sees; nothing else spells them.

    DATA and FSDP both split the batch. FSDP additionally splits parameters and
    optimizer state (`Fsdp`); MODEL is for tensor parallelism via `Custom` specs.
    """

    DATA = "data"
    FSDP = "fsdp"
    MODEL = "model"


# The batch axis is split over every data-parallel mesh axis.
BATCH_AXES: tuple[str, ...] = (Axis.DATA.value, Axis.FSDP.value)


def axis_spec(*axes: Axis | tuple[Axis, ...] | None) -> P:
    """A `PartitionSpec` from `Axis` members -- `axis_spec(None, Axis.MODEL)`.

    Args:
      *axes: one entry per array dim: an `Axis`, a tuple of them (that dim split
        over several mesh axes), or None (unsplit).

    Returns:
      The spec, with axes spelled by name.
    """

    def name(a: Axis | tuple[Axis, ...] | None) -> str | tuple[str, ...] | None:
        """The name JAX uses for one dim's entry.

        Args:
          a: an `Axis`, a tuple of them, or None.

        Returns:
          The axis name, a tuple of names, or None.
        """
        match a:
            case None:
                return None
            case Axis():
                return a.value
            case tuple():
                return tuple(x.value for x in a)

    return P(*(name(a) for a in axes))


@attrs.frozen(kw_only=True)
class MeshConfig:
    """Mesh shape. Exactly one axis may be -1, meaning "every remaining device"."""

    # Pure data-parallel axis.
    data: int = attrs.field(default=-1, validator=v.or_(v.gt(0), v.in_((-1,))))
    # Data-parallel axis that also splits parameters and optimizer state.
    fsdp: int = attrs.field(default=1, validator=v.or_(v.gt(0), v.in_((-1,))))
    # Tensor-parallel axis.
    model: int = attrs.field(default=1, validator=v.or_(v.gt(0), v.in_((-1,))))

    def __attrs_post_init__(self) -> None:
        """Check that at most one axis is -1.

        Raises:
          ValueError: if more than one axis is -1.
        """
        if (self.data, self.fsdp, self.model).count(-1) > 1:
            raise ValueError(f"at most one mesh axis may be -1: {self}")

    def shape(self, num_devices: int) -> tuple[int, int, int]:
        """Concrete `(data, fsdp, model)` sizes for `num_devices` devices.

        Args:
          num_devices: devices in the mesh.

        Returns:
          The sizes, with any -1 filled in; their product is `num_devices`.

        Raises:
          ValueError: if the fixed sizes do not divide `num_devices`, or use a
            different number of devices than there are.
        """
        sizes = (self.data, self.fsdp, self.model)
        known = math.prod(s for s in sizes if s != -1)
        if num_devices % known:
            raise ValueError(f"{num_devices} devices do not divide into {self}")
        filled = tuple(num_devices // known if s == -1 else s for s in sizes)
        if math.prod(filled) != num_devices:
            raise ValueError(
                f"mesh {filled} uses {math.prod(filled)} devices, have {num_devices}"
            )
        return cast(tuple[int, int, int], filled)


# --- State sharding strategies -------------------------------------------------


@attrs.frozen(kw_only=True)
class Replicated:
    """Every device holds the whole state: plain data parallelism."""


@attrs.frozen(kw_only=True)
class Fsdp:
    """Shard each large array's largest evenly divisible dim over `Axis.FSDP`.

    Shape-driven, so optimizer moments follow their parameters with no extra
    rules. Arrays below `min_size` elements stay replicated: splitting a bias
    costs more in communication than it saves in memory.
    """

    # Arrays with fewer elements stay replicated.
    min_size: int = attrs.field(default=2**14, validator=v.gt(0))


@attrs.frozen(kw_only=True)
class Custom[StateT]:
    """Hand-written specs: abstract state -> a same-structure tree of `PartitionSpec`.

    For layouts a heuristic cannot guess: tensor parallelism over `Axis.MODEL`,
    or an RL task sharding its environments over the batch axes.
    """

    # Abstract state -> a same-structure tree of `PartitionSpec`.
    specs: Callable[[StateT], Any]


@attrs.frozen(kw_only=True)
class Rule:
    """Map one logical axis -- a model's own enum member -- to a mesh axis.

    `mesh=None` keeps that logical axis unsplit (the default for any logical
    axis without a rule).
    """

    # The model's logical axis.
    logical: enum.Enum
    # Where it lives; None keeps it unsplit.
    mesh: Axis | None


def _unique_logical(
    instance: "Logical",
    attribute: "attrs.Attribute[tuple[Rule, ...]]",
    value: tuple[Rule, ...],
) -> None:
    """attrs validator: no logical axis may have two rules.

    Args:
      instance: the `Logical` being built; unused.
      attribute: the field being validated; unused.
      value: the proposed rules.

    Raises:
      ValueError: if two rules name the same logical axis.
    """
    names = [r.logical for r in value]
    if len(set(names)) != len(names):
        raise ValueError(f"a logical axis has more than one rule: {names}")


@attrs.frozen(kw_only=True)
class Logical:
    """Layout from the model's own annotations, mapped through `rules`.

    Layers declare what each weight dim *means* -- `jaxlit.common.nn.partitioning.partitioned(init,
    Feature.EMBED, Feature.HIDDEN)` -- and the rules decide where each meaning
    lives on the mesh. The same model then trains replicated, FSDP, tensor
    parallel or both by swapping rules, with no change to its code.

    Optimizer moments are covered for free: optax maps over the annotated
    parameter boxes, so `mu`/`nu` carry the same annotations. Unannotated
    leaves (step, rng, LayerNorm scales, ...) are replicated.
    """

    # At most one rule per logical axis.
    rules: tuple[Rule, ...] = attrs.field(default=(), validator=_unique_logical)

    def mesh_axis(self, logical: str | None) -> str | None:
        """The mesh axis a logical axis maps to.

        Args:
          logical: a logical axis name from a parameter annotation, or None.

        Returns:
          The mesh axis name, or None if the axis is unsplit or has no rule.
        """
        for rule in self.rules:
            if rule.logical.value == logical:
                return None if rule.mesh is None else rule.mesh.value
        return None


type StateSharding[StateT] = Replicated | Fsdp | Custom[StateT] | Logical


def _is_box(x: object) -> bool:
    """Whether `x` is a logically partitioned parameter box, to stop tree maps there.

    Args:
      x: any pytree node.

    Returns:
      True for an `nn.LogicallyPartitioned`.
    """
    return isinstance(x, nn.LogicallyPartitioned)


def logical_specs(abstract: object, strategy: Logical) -> Any:
    """Specs for `Logical`: annotated leaves through the rules, the rest replicated.

    Args:
      abstract: the abstract state, with parameter boxes still in place.
      strategy: the rules mapping logical axes to mesh axes.

    Returns:
      A tree shaped like `abstract`, with a boxed `PartitionSpec` for each
      annotated leaf and `P()` for every other leaf.

    Raises:
      ValueError: if two dims of one array land on the same mesh axis.
    """

    def spec(x: object) -> object:
        """The spec of one leaf.

        Args:
          x: a leaf, or an annotated parameter box.

        Returns:
          The box with its value replaced by a spec, or `P()`.

        Raises:
          ValueError: if two of the box's dims map to the same mesh axis.
        """
        if isinstance(x, nn.LogicallyPartitioned):
            names = x.names
            axes = [strategy.mesh_axis(n) for n in names]
            used = [a for a in axes if a is not None]
            if len(set(used)) != len(used):
                # Logical axes may share a mesh axis, but not on one array.
                raise ValueError(f"{names} put two dims of one array on {used}")
            return x.replace_boxed(P(*axes))
        return P()

    return jax.tree.map(spec, abstract, is_leaf=_is_box)


def fsdp_spec(shape: Sequence[int], axis_size: int, min_size: int) -> P:
    """The `Fsdp` rule for one array.

    Splits the largest dim divisible by `axis_size`, ties going to the first;
    small or indivisible arrays stay replicated.

    Args:
      shape: the array's shape.
      axis_size: size of the FSDP mesh axis.
      min_size: arrays with fewer elements stay replicated.

    Returns:
      `P()` or a spec splitting one dim over `Axis.FSDP`.
    """
    if axis_size == 1 or math.prod(shape) < min_size:
        return P()
    candidates = [i for i, d in enumerate(shape) if d % axis_size == 0]
    if not candidates:
        return P()
    dim = max(candidates, key=lambda i: shape[i])
    return P(*(Axis.FSDP.value if i == dim else None for i in range(len(shape))))


def _is_spec(x: object) -> bool:
    """Whether `x` is a `PartitionSpec`, to stop tree maps there.

    Args:
      x: any pytree node.

    Returns:
      True for a `PartitionSpec`.
    """
    return isinstance(x, P)


# --- Batches -----------------------------------------------------------------


def batch_size_of(batch: object) -> int | None:
    """Leading dim shared by every leaf; None for a leafless batch (`NoBatch`).

    Args:
      batch: a pytree of arrays.

    Returns:
      The batch size, or None if `batch` has no leaves.

    Raises:
      ValueError: if leaves disagree on their leading dim.
    """
    sizes = {np.shape(leaf)[0] for leaf in jax.tree.leaves(batch)}
    if not sizes:
        return None
    if len(sizes) > 1:
        raise ValueError(f"batch leaves disagree on the batch dim: {sorted(sizes)}")
    return sizes.pop()


def pad_batch[BatchT](batch: BatchT, size: int) -> BatchT:
    """Pad every leaf's leading dim to `size` with zeros, on host.

    Args:
      batch: a pytree of arrays, each with at most `size` rows.
      size: the padded batch size.

    Returns:
      The batch with NumPy leaves of `size` rows.
    """

    def pad(x: HostOrDeviceArray) -> np.ndarray:
        """Zero-pad one leaf.

        Args:
          x: a leaf.

        Returns:
          `x` as NumPy, with zero rows appended up to `size`.
        """
        x = np.asarray(x)
        widths = [(0, size - x.shape[0])] + [(0, 0)] * (x.ndim - 1)
        return np.pad(x, widths)

    return jax.tree.map(pad, batch)


@struct.dataclass
class EvalBatch[BatchT]:
    """A global eval batch and which of its rows are real examples."""

    # The global batch, padded to the agreed size.
    batch: BatchT
    # `(b,)` bool: True for real rows, False for padding.
    mask: jax.Array


# --- Partitioner -------------------------------------------------------------


@attrs.frozen(kw_only=True)
class Partitioner:
    """A mesh plus everything that places arrays on it."""

    # The `(data, fsdp, model)` device mesh.
    mesh: Mesh

    @classmethod
    def create(
        cls,
        config: MeshConfig = MeshConfig(),
        # `jax.Device` is a runtime alias the type checker cannot use as a type.
        devices: Sequence[Any] | None = None,
    ) -> "Partitioner":
        """Over every device in the job, unless `devices` says otherwise.

        Args:
          config: the mesh shape.
          devices: devices to build the mesh over. Defaults to `jax.devices()`.

        Returns:
          A partitioner over a `(data, fsdp, model)` mesh with auto axis types.

        Raises:
          ValueError: if `config` does not fit the number of devices.
        """
        devices = jax.devices() if devices is None else devices
        mesh = jax.make_mesh(
            config.shape(len(devices)),
            tuple(a.value for a in Axis),
            # Auto: GSPMD propagates shardings through the step, which is what
            # lets task code stay sharding-unaware.
            axis_types=(AxisType.Auto,) * len(Axis),
            devices=devices,
        )
        return cls(mesh=mesh)

    def size(self, axis: Axis) -> int:
        """Size of one mesh axis.

        Args:
          axis: the axis.

        Returns:
          Its number of devices.
        """
        return self.mesh.shape[axis.value]

    @property
    def data_shards(self) -> int:
        """How many ways the batch is split.

        Returns:
          `size(DATA) * size(FSDP)`.
        """
        return self.size(Axis.DATA) * self.size(Axis.FSDP)

    @property
    def local_batch_multiple(self) -> int:
        """A process-local batch must be a multiple of this.

        Returns:
          Data shards per process, at least 1.
        """
        return max(1, self.data_shards // jax.process_count())

    @property
    def replicated(self) -> NamedSharding:
        """The sharding that puts a full copy on every device.

        Returns:
          `NamedSharding(mesh, P())`.
        """
        return NamedSharding(self.mesh, P())

    def batch_sharding(self, leading: int = 0) -> NamedSharding:
        """Batch dim split over the data axes, after `leading` unsplit dims.

        `leading=1` for the `(steps_per_call, batch, ...)` stacks the loop feeds.

        Args:
          leading: unsplit dims before the batch dim.

        Returns:
          The sharding.
        """
        return NamedSharding(self.mesh, P(*([None] * leading), BATCH_AXES))

    def to_global[BatchT](self, local: BatchT, leading: int = 0) -> BatchT:
        """This process's slice of a batch -> the global, sharded batch.

        Every process passes its own rows; the global batch is their
        concatenation in process order.

        Args:
          local: this process's rows of every leaf.
          leading: unsplit dims before the batch dim.

        Returns:
          The global batch, its batch dim sharded over the data axes.

        Raises:
          ValueError: if a leaf's local batch is not a multiple of
            `local_batch_multiple`.
        """
        sharding = self.batch_sharding(leading)

        def place(x: HostOrDeviceArray) -> jax.Array:
            """Assemble one leaf's global array.

            Args:
              x: this process's rows of the leaf.

            Returns:
              The global array.

            Raises:
              ValueError: if the local rows do not split over the local data shards.
            """
            x = np.asarray(x)
            if x.shape[leading] % self.local_batch_multiple:
                raise ValueError(
                    f"process-local batch of {x.shape[leading]} does not split over "
                    f"{self.local_batch_multiple} local data shards"
                )
            return jax.make_array_from_process_local_data(sharding, x)

        return jax.tree.map(place, local)

    def replicate[T](self, tree: T) -> T:
        """Host values every process agrees on -> replicated global arrays.

        Args:
          tree: host values, identical on every process.

        Returns:
          The same tree of replicated global arrays.
        """
        return jax.tree.map(
            lambda x: jax.make_array_from_process_local_data(
                self.replicated, np.asarray(x)
            ),
            tree,
        )

    def specs[StateT](self, abstract: StateT, strategy: StateSharding[StateT]) -> Any:
        """A tree of `PartitionSpec` shaped like `abstract`.

        Args:
          abstract: the abstract state.
          strategy: how to lay it out.

        Returns:
          One spec per leaf.
        """
        match strategy:
            case Replicated():
                return jax.tree.map(lambda _: P(), abstract)
            case Fsdp(min_size=min_size):
                axis = self.size(Axis.FSDP)
                return jax.tree.map(
                    lambda x: fsdp_spec(np.shape(x), axis, min_size), abstract
                )
            case Custom(specs=fn):
                return fn(abstract)
            case Logical():
                return logical_specs(abstract, strategy)

    def shardings[StateT](
        self, abstract: StateT, strategy: StateSharding[StateT]
    ) -> Any:
        """A tree of `NamedSharding` shaped like `abstract`.

        Args:
          abstract: the abstract state.
          strategy: how to lay it out.

        Returns:
          One sharding on this mesh per leaf.
        """
        return jax.tree.map(
            lambda p: NamedSharding(self.mesh, p),
            self.specs(abstract, strategy),
            is_leaf=_is_spec,
        )

    def abstract_state[StateT, BatchT](
        self,
        init: Callable[[PRNGKey, BatchT], StateT],
        rng: PRNGKey,
        example: BatchT,
        strategy: StateSharding[StateT],
    ) -> StateT:
        """`jax.eval_shape(init)` with each leaf carrying its sharding.

        What orbax needs to restore straight into the sharded layout, rather
        than gathering a full copy onto one device first.

        Args:
          init: builds the state from a key and an example batch.
          rng: passed to `init`; only traced.
          example: passed to `init`; only traced.
          strategy: how to lay out the state.

        Returns:
          `ShapeDtypeStruct` leaves with shapes, dtypes and shardings.
        """
        abstract = jax.eval_shape(init, rng, example)
        shardings = self.shardings(abstract, strategy)
        return jax.tree.map(
            lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
            abstract,
            shardings,
        )

    def eval_batches[BatchT](
        self, batches: Iterable[BatchT]
    ) -> Iterator[EvalBatch[BatchT]]:
        """Process-local eval batches -> equal-shaped, masked global batches.

        All processes agree on a batch size (the largest first batch, rounded up
        to split over the local data shards) and keep going until every one of
        them has run out, feeding fully masked batches once their own data ends.
        A collective: every process must iterate it to the end.

        Args:
          batches: this process's eval batches; its first must be its largest.

        Yields:
          Global batches with a `(b,)` mask of real rows; leafless batches get a
          `(0,)` mask.

        Raises:
          ValueError: if any process has no batches, or a later batch is larger
            than the agreed size.
        """
        it = iter(batches)
        first = next(it, None)
        has_any = first is not None
        if not host_all(has_any):
            raise ValueError("every process needs at least one eval batch")
        assert first is not None
        local = batch_size_of(first)
        if local is None:  # leafless: nothing to pad, nothing to split
            yield from self._leafless(first, it)
            return

        multiple = self.local_batch_multiple
        size = math.ceil(host_max(local) / multiple) * multiple
        template = pad_batch(first, size)
        current: BatchT | None = first
        while host_any(current is not None):
            if current is None:
                batch, real = template, 0
            else:
                real = batch_size_of(current) or 0
                if real > size:
                    raise ValueError(
                        f"eval batch of {real} exceeds the agreed size {size}; "
                        "the first eval batch must be the largest"
                    )
                batch = pad_batch(current, size)
            mask = np.arange(size) < real
            yield EvalBatch(
                batch=self.to_global(batch),
                mask=cast(jax.Array, self.to_global(mask)),
            )
            current = next(it, None)

    def _leafless[BatchT](
        self, first: BatchT, rest: Iterator[BatchT]
    ) -> Iterator[EvalBatch[BatchT]]:
        """`eval_batches` for leafless batches: nothing to pad, nothing to split.

        Args:
          first: this process's first batch.
          rest: its remaining batches.

        Yields:
          Each batch with an empty replicated mask, repeating `first` once this
          process runs out, until every process has.
        """
        empty = cast(jax.Array, self.replicate(np.zeros((0,), dtype=bool)))
        current: BatchT | None = first
        while host_any(current is not None):
            yield EvalBatch(batch=first if current is None else current, mask=empty)
            current = next(rest, None)


def all_true(batch: object) -> jax.Array:
    """The mask for a batch with no padding.

    Args:
      batch: a pytree of arrays.

    Returns:
      `(b,)` all True, or `(0,)` if `batch` is leafless.
    """
    return jnp.ones((batch_size_of(batch) or 0,), dtype=bool)
