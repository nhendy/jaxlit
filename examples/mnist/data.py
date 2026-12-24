"""MNIST as typed batches through a Grain pipeline.

Loaded from the Keras `mnist.npz` mirror rather than tensorflow-datasets: tfds
imports TensorFlow, which segfaults alongside Grain in one process.
"""

import enum
import pathlib
import urllib.request
from collections.abc import Iterable, Mapping

import attrs
import eincheck
import grain
import numpy as np
from flax import struct

from jaxlit.distributed import Shard, primary_first
from jaxlit.types import HostOrDeviceArray

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
# Under the repo's git-ignored /datasets/.
DEFAULT_DIR = pathlib.Path(__file__).resolve().parents[2] / "datasets" / "mnist"


@eincheck.check_data(image="*n b 28 28 1", label="*n b")
@struct.dataclass
class MnistBatch:
    """A batch of images and their labels."""

    # Float32 in [0, 1].
    image: HostOrDeviceArray
    # Int32 digit, 0-9.
    label: HostOrDeviceArray


class Split(enum.Enum):
    """Which MNIST split to load."""

    TRAIN = enum.auto()
    TEST = enum.auto()


@attrs.frozen(kw_only=True)
class MnistArrays:
    """A whole split in memory."""

    # `(n, 28, 28, 1)` float32 in [0, 1].
    images: np.ndarray = attrs.field(eq=False)
    # `(n,)` int32 digits.
    labels: np.ndarray = attrs.field(eq=False)

    def __len__(self) -> int:
        """The number of examples.

        Returns:
          The label count.
        """
        return len(self.labels)


def download(directory: pathlib.Path = DEFAULT_DIR) -> pathlib.Path:
    """Fetch `mnist.npz` into `directory`, unless it is already there.

    Args:
      directory: created if missing.

    Returns:
      The file's path.
    """
    path = directory / "mnist.npz"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return path


def load(split: Split, directory: pathlib.Path = DEFAULT_DIR) -> MnistArrays:
    """One split, scaled to [0, 1] with a channel axis.

    Downloads the file first if needed, one process at a time.

    Args:
      split: train (60k) or test (10k).
      directory: where `mnist.npz` lives.

    Returns:
      `(n, 28, 28, 1)` float32 images and `(n,)` int32 labels.
    """
    with primary_first():
        path = download(directory)
    with np.load(path) as npz:
        match split:
            case Split.TRAIN:
                images, labels = npz["x_train"], npz["y_train"]
            case Split.TEST:
                images, labels = npz["x_test"], npz["y_test"]
    return MnistArrays(
        images=(images.astype(np.float32) / 255.0)[..., None],
        labels=labels.astype(np.int32),
    )


@attrs.frozen
class Gather:
    """Grain map: a batch of indices -> a `MnistBatch`."""

    # The split to gather from.
    arrays: MnistArrays

    def __call__(self, indices: np.ndarray) -> MnistBatch:
        """Gather the indexed examples.

        Args:
          indices: `(b,)` example indices.

        Returns:
          Those examples as a batch.
        """
        return MnistBatch(
            image=self.arrays.images[indices], label=self.arrays.labels[indices]
        )


def batches(
    arrays: MnistArrays,
    *,
    batch_size: int,
    seed: int,
    training: bool,
    shard: Shard | None = None,
    start: int = 0,
) -> grain.IterDataset[MnistBatch]:
    """Training: shuffled, repeated forever, full batches. Eval: one ordered pass.

    The result is re-iterable, which `jaxlit.callbacks.Evaluate` relies on.
    `batch_size` is global; each process reads its `shard` of every batch (by
    default, one slice per process). The shuffled stream is what gets sliced, so
    a global batch holds the same examples however many processes read it.

    Args:
      arrays: the split's images and labels.
      batch_size: examples per batch, over all processes.
      seed: seeds the training shuffle.
      training: shuffle, repeat and drop the short batch; else one ordered pass.
      shard: which rows this process reads.
      start: batches to skip, without reading them.

    Returns:
      A dataset of `MnistBatch`es.
    """
    shard = Shard.current() if shard is None else shard
    ds = grain.MapDataset.range(len(arrays))
    if training:
        ds = ds.shuffle(seed=seed).repeat()
    ds = ds[shard.index :: shard.count]
    ds = ds.batch(shard.local_size(batch_size), drop_remainder=training)
    return ds[start:].map(Gather(arrays)).to_iter_dataset()


@attrs.frozen(kw_only=True)
class MnistData:
    """The MNIST splits as a `jaxlit.data.Data`: train shuffled, test in order."""

    # Training examples per batch, over all processes.
    batch_size: int = attrs.field(default=128, validator=attrs.validators.gt(0))
    # Eval examples per batch, over all processes.
    eval_batch_size: int = attrs.field(default=1000, validator=attrs.validators.gt(0))
    # Where `mnist.npz` lives; downloaded there on first use.
    directory: pathlib.Path = attrs.field(default=DEFAULT_DIR, converter=pathlib.Path)

    def train(self, *, seed: int, shard: Shard, start: int) -> Iterable[MnistBatch]:
        """The training split: shuffled, endless, this process's rows.

        Args:
          seed: seeds the shuffle.
          shard: which rows this process reads.
          start: batches already trained on.

        Returns:
          The batches.
        """
        return batches(
            load(Split.TRAIN, self.directory),
            batch_size=self.batch_size,
            seed=seed,
            training=True,
            shard=shard,
            start=start,
        )

    def eval(self, *, shard: Shard) -> Mapping[str, Iterable[MnistBatch]]:
        """The test split, one ordered pass, as the `test` eval set.

        Args:
          shard: which rows this process reads.

        Returns:
          `{"test": batches}`.
        """
        test = batches(
            load(Split.TEST, self.directory),
            batch_size=self.eval_batch_size,
            seed=0,
            training=False,
            shard=shard,
        )
        return {"test": test}
