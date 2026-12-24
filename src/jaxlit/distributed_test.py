"""Distributed training on fake CPU devices and fake hosts.

Unit tests run in-process on the one default CPU device. The layout tests run
`jaxlit.testing.toy` in fresh processes -- one faking 8 devices, or two faking
2 devices each and talking over gloo -- and hold them to the in-process
single-device run of the same task on the same global batches.
"""

import enum
import pathlib

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import PartitionSpec as P

from examples.mnist import data
from jaxlit.callbacks import evaluate
from jaxlit.common.nn.partitioning import partitioned
from jaxlit.distributed import (
    Axis,
    Coordinator,
    Logical,
    MeshConfig,
    Partitioner,
    Replicated,
    Rule,
    Shard,
    batch_size_of,
    fsdp_spec,
    pad_batch,
)
from jaxlit.parallelism import ParallelismConfig
from jaxlit.run import run
from jaxlit.testing import multidevice, multiprocess, toy


@pytest.fixture(scope="module")
def reference() -> toy.ToyResult:
    """The toy task trained in-process on the one default CPU device.

    Returns:
      Its result, shared by the module's layout tests.
    """
    assert len(jax.devices()) == 1, "the reference must be single-device"
    return toy.run(MeshConfig(), Replicated())


# --- unit ---------------------------------------------------------------------


def test_mesh_fills_one_axis() -> None:
    """A -1 axis takes every device the fixed axes leave."""
    assert MeshConfig().shape(8) == (8, 1, 1)
    assert MeshConfig(data=2, fsdp=-1).shape(8) == (2, 4, 1)
    assert MeshConfig(data=2, fsdp=2, model=2).shape(8) == (2, 2, 2)


@pytest.mark.parametrize(
    "config, devices",
    [(MeshConfig(data=3), 8), (MeshConfig(data=2, fsdp=2), 8), (MeshConfig(fsdp=3), 8)],
)
def test_mesh_rejects_wrong_device_counts(config: MeshConfig, devices: int) -> None:
    """Mesh shapes that do not use exactly the given devices are rejected.

    Args:
      config: the mesh shape.
      devices: the device count it does not fit.
    """
    with pytest.raises(ValueError):
        config.shape(devices)


def test_mesh_allows_one_wildcard() -> None:
    """Two -1 axes are rejected."""
    with pytest.raises(ValueError):
        MeshConfig(data=-1, fsdp=-1)


def test_coordinator_validates_process_id() -> None:
    """`process_id` must be below `num_processes`."""
    with pytest.raises(ValueError):
        Coordinator(address="localhost:1", num_processes=2, process_id=2)


def test_fsdp_rule() -> None:
    """FSDP splits the largest divisible dim of large arrays only."""
    assert fsdp_spec((256, 4), 4, 1024) == P("fsdp", None)
    assert fsdp_spec((16, 256), 4, 1024) == P(None, "fsdp")
    assert fsdp_spec((256,), 4, 1024) == P()  # small: replicated
    assert fsdp_spec((1023, 3), 4, 16) == P()  # nothing divides
    assert fsdp_spec((), 4, 1) == P()
    assert fsdp_spec((256, 4), 1, 1) == P()  # no FSDP axis


def test_pad_batch() -> None:
    """Padding adds zero rows; `batch_size_of` checks leaves agree."""
    batch = toy.ToyBatch(x=np.ones((5, 2)), y=np.ones((5,)))
    padded = pad_batch(batch, 8)
    assert batch_size_of(padded) == 8
    assert np.asarray(padded.x)[5:].sum() == 0
    assert batch_size_of(toy.ToyBatch(x=np.ones((0, 2)), y=np.ones((0,)))) == 0
    with pytest.raises(ValueError):
        batch_size_of(toy.ToyBatch(x=np.ones((5, 2)), y=np.ones((4,))))


def test_single_process_shard_is_everything() -> None:
    """One process reads the single shard."""
    assert Shard.current() == Shard(index=0, count=1)


def test_shard_divides_a_global_batch() -> None:
    """Each process gets an equal part; an uneven split is refused."""
    assert Shard(index=1, count=4).local_size(128) == 32
    for size in (0, 130):
        with pytest.raises(ValueError, match="does not split evenly"):
            Shard(index=0, count=4).local_size(size)


def test_mnist_shards_are_disjoint() -> None:
    """Two shards of MNIST cover every example exactly once."""
    arrays = data.MnistArrays(
        images=np.zeros((10, 28, 28, 1), np.float32),
        labels=np.arange(10, dtype=np.int32),
    )
    seen = [
        np.concatenate(
            [
                np.asarray(b.label)
                for b in data.batches(
                    arrays,
                    batch_size=4,
                    seed=0,
                    training=False,
                    shard=Shard(index=i, count=2),
                )
            ]
        )
        for i in range(2)
    ]
    assert set(seen[0]).isdisjoint(seen[1])
    assert sorted(np.concatenate(seen)) == list(range(10))


def test_eval_pads_and_counts_every_example(reference: toy.ToyResult) -> None:
    """37 examples in batches of 8: the short last batch is padded and masked.

    Args:
      reference: the in-process single-device run.
    """
    assert reference.eval_count == toy.EVAL_EXAMPLES


def test_eval_rejects_a_batch_larger_than_the_first() -> None:
    """An eval batch larger than the first, which fixes the size, is an error."""
    task = toy.ToyTask()
    set_ = toy.eval_set()
    small, large = toy.eval_batches(set_, 4)[0], toy.eval_batches(set_, 8)[0]
    state = jax.jit(task.init)(jax.random.key(0), small)
    with pytest.raises(ValueError, match="largest"):
        evaluate(task, state, (small, large), partitioner=Partitioner.create())


# --- fake devices, one process -------------------------------------------------


def _assert_matches(got: toy.ToyResult, want: toy.ToyResult) -> None:
    """Assert two runs agree on eval count, eval loss and every parameter.

    Args:
      got: the run under test.
      want: the reference run.
    """
    assert got.eval_count == want.eval_count
    assert got.eval_loss == pytest.approx(want.eval_loss, rel=1e-5)
    for a, b in zip(got.leaves, want.leaves, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_data_parallel_matches_one_device(
    tmp_path: pathlib.Path, reference: toy.ToyResult
) -> None:
    """8-way data parallelism trains replicated params equal to one device's.

    Args:
      tmp_path: holds the worker's output.
      reference: the in-process single-device run.
    """
    out = str(tmp_path / "dp.npz")
    multidevice.run_with_devices("jaxlit.testing.toy:dp", out, devices=8)
    devices, got = toy.unpack(multidevice.load(out))
    assert devices == 8
    assert set(got.specs) == {"P()"}
    _assert_matches(got, reference)


def test_fsdp_matches_one_device(
    tmp_path: pathlib.Path, reference: toy.ToyResult
) -> None:
    """2x4 data x FSDP splits both kernels and trains params equal to one device's.

    Args:
      tmp_path: holds the worker's output.
      reference: the in-process single-device run.
    """
    out = str(tmp_path / "fsdp.npz")
    multidevice.run_with_devices("jaxlit.testing.toy:fsdp", out, devices=8)
    devices, got = toy.unpack(multidevice.load(out))
    assert devices == 8
    # Both kernels are split; the biases are below `min_size`.
    assert sorted(got.specs) == sorted(
        ["P()", "P()", "P('fsdp', None)", "P(None, 'fsdp')"]
    )
    _assert_matches(got, reference)


def test_resume_reshards_the_checkpoint(tmp_path: pathlib.Path) -> None:
    """A run saved under FSDP resumes under data parallelism, resharded.

    The resumed params equal those of the same two runs on one device, so the
    checkpoint was restored whole, only placed differently.

    Args:
      tmp_path: holds the worker's output and the reference's workdir.
    """
    out = str(tmp_path / "reshard.npz")
    multidevice.run_with_devices("jaxlit.testing.toy:reshard", out, devices=8)
    step, before, after, *leaves = multidevice.load(out)
    assert int(step) == 20
    assert "P('fsdp', None)" in [str(s) for s in before]
    assert {str(s) for s in after} == {"P()"}

    workdir = tmp_path / "reference"
    run(toy.resume_config(10, ParallelismConfig()), workdir=workdir)
    reference = run(toy.resume_config(20, ParallelismConfig()), workdir=workdir)
    for got, want in zip(leaves, toy.flat_params(reference), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


# --- fake hosts ------------------------------------------------------------------


def test_two_processes(tmp_path: pathlib.Path, reference: toy.ToyResult) -> None:
    """Two fake hosts train, evaluate, checkpoint and stop in agreement.

    Each process matches the single-device reference, counts every eval
    example once despite uneven shards, restores the shared checkpoint, and
    stops with the other when only one votes to. Files come from process 0.

    Args:
      tmp_path: the shared workdir.
      reference: the in-process single-device run.
    """
    outs = multiprocess.launch(2, tmp_path)
    results = [multidevice.load(o) for o in outs]
    for i, (index, loss, count, restored, stopped_at, _writers, *leaves) in enumerate(
        results
    ):
        assert int(index) == i
        # Uneven eval shards (24 + 13 rows) still count each example once.
        assert int(count) == toy.EVAL_EXAMPLES
        assert float(loss) == pytest.approx(reference.eval_loss, rel=1e-5)
        # One checkpoint, written by both, restores to the trained state.
        assert bool(restored)
        # Only process 1 asked to stop; both did, at the same step.
        assert int(stopped_at) == multiprocess.STOP_AT
        for a, b in zip(leaves, reference.leaves, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    # Files come from the primary only: process 0 gets logging, TensorBoard and
    # CSV writers, process 1 logging alone.
    assert [int(r[5]) for r in results] == [3, 1]
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "config.yaml").exists()


def test_two_processes_through_faults(
    tmp_path: pathlib.Path, reference: toy.ToyResult
) -> None:
    """Separate disks are refused; a SIGTERM to one process saves and stops both.

    Args:
      tmp_path: the shared workdir.
      reference: a run that was never interrupted.
    """
    outs = multiprocess.launch(2, tmp_path, module="jaxlit.testing.faults")
    for i, out in enumerate(outs):
        error, found, code, step, final, *leaves = multidevice.load(out)
        assert "not shared by all 2 processes" in str(error)
        # Process 0 went first, so only process 1 found its file.
        assert bool(found) == (i == 1)
        assert (int(code), int(step), int(final)) == (143, 15, 20)
        for a, b in zip(leaves, reference.leaves, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


# --- logical rules -------------------------------------------------------------


class _Feature(enum.Enum):
    """Logical axes of `_Annotated`'s weights."""

    EMBED = "embed"
    HIDDEN = "hidden"
    HEADS = "heads"


class _Annotated(nn.Module):
    """Two annotated Dense layers around an unannotated LayerNorm."""

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Embed, normalize, project back.

        Args:
          x: `(b, 4)` inputs.

        Returns:
          `(b, 4)` outputs.
        """
        init = nn.initializers.lecun_normal()
        h = nn.Dense(8, kernel_init=partitioned(init, _Feature.EMBED, _Feature.HIDDEN))(
            x
        )
        return nn.Dense(
            4, kernel_init=partitioned(init, _Feature.HIDDEN, _Feature.EMBED)
        )(nn.LayerNorm()(h))


def _abstract() -> object:
    """Abstract params and Adam state of `_Annotated`, boxes in place.

    Returns:
      `(params, opt_state)` as `ShapeDtypeStruct` leaves.
    """
    tx = optax.adam(1e-3)

    def init(rng: jax.Array) -> object:
        """Initialize params and Adam state.

        Args:
          rng: key for parameter init.

        Returns:
          `(params, opt_state)`.
        """
        params = _Annotated().init(rng, jnp.ones((1, 4)))
        return params, tx.init(params)

    return jax.eval_shape(init, jax.random.key(0))


def test_logical_rules_place_annotated_dims() -> None:
    """Rules place annotated dims; Adam's moments follow; the rest is replicated."""
    strategy = Logical(rules=(Rule(logical=_Feature.HIDDEN, mesh=Axis.MODEL),))
    params, opt_state = nn.unbox(Partitioner.create().specs(_abstract(), strategy))
    assert params["params"]["Dense_0"]["kernel"] == P(None, "model")
    assert params["params"]["Dense_1"]["kernel"] == P("model", None)
    # Unannotated leaves are replicated.
    assert params["params"]["LayerNorm_0"]["scale"] == P()
    # Adam's moments inherit the annotations.
    assert opt_state[0].mu["params"]["Dense_1"]["kernel"] == P("model", None)


def test_logical_rules_without_a_match_replicate() -> None:
    """Without rules, everything is replicated."""
    specs = Partitioner.create().specs(_abstract(), Logical())
    assert set(
        jax.tree.leaves(nn.unbox(specs), is_leaf=lambda x: isinstance(x, P))
    ) == {
        P(),
        P(None, None),
    }


def test_logical_rules_validate() -> None:
    """Duplicate rules are rejected, and so are two dims of one array on one axis."""
    with pytest.raises(ValueError, match="more than one rule"):
        Logical(
            rules=(
                Rule(logical=_Feature.HIDDEN, mesh=Axis.MODEL),
                Rule(logical=_Feature.HIDDEN, mesh=Axis.FSDP),
            )
        )
    # Sharing a mesh axis is fine across arrays, not within one.
    clash = Logical(
        rules=(
            Rule(logical=_Feature.HIDDEN, mesh=Axis.MODEL),
            Rule(logical=_Feature.EMBED, mesh=Axis.MODEL),
        )
    )
    with pytest.raises(ValueError, match="two dims of one array"):
        Partitioner.create().specs(_abstract(), clash)
