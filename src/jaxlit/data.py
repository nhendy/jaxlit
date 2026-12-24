"""Where a run's batches come from, kept apart from the task that consumes them."""

from collections.abc import Iterable, Mapping
from typing import Protocol

from jaxlit.distributed import Shard


class Data[BatchT](Protocol):
    """Training and eval batches for a task; any class with these two methods.

    There is no base class to subclass: a frozen attrs class whose fields are
    its settings (paths, batch size, augmentation) and which defines `train`
    and `eval` is data. `ExperimentConfig` joins it to a task, so the same task
    trains on any data that yields its batch type, and the same data feeds any
    task that reads it.

    Both methods are plain host-side Python, called once per run by
    `jaxlit.run.run` before anything is compiled. `jaxlit.loop.fit` takes its
    batches as arguments instead, so a run driven by `fit` alone needs none.
    """

    def train(self, *, seed: int, shard: Shard, start: int) -> Iterable[BatchT]:
        """Training batches for this process, from number `start` on.

        Typically endless and shuffled. Each batch is this process's slice of
        the global batch (`shard` says which); a task that makes its own data
        on device yields `itertools.repeat(NoBatch())`.

        The sequence must depend only on the settings, `seed` and `shard`: a
        resumed run asks for the same one from batch `start` on, so it trains on
        exactly the batches it had left. With Grain that is a slice, which skips
        without reading: `ds.batch(...)[start:]`. A generator can seed each batch
        by its index, or drop the first `start` with `itertools.islice`.

        Args:
          seed: `LoopConfig.seed`; seeds shuffling.
          shard: which slice of the data this process reads. Batch sizes are
            global: yield `shard.local_size(batch_size)` rows.
          start: batches already trained on; 0 for a fresh run.

        Returns:
          The batches.
        """
        ...

    def eval(self, *, shard: Shard) -> Mapping[str, Iterable[BatchT]]:
        """Named eval sets for this process; `{}` for none.

        Each set must be re-iterable (a tuple, a Grain dataset), not a
        generator: it is passed over afresh on every evaluation. Its metrics
        are logged as `eval/<name>/...`.

        Args:
          shard: which slice of the data this process reads.

        Returns:
          Eval sets by name.
        """
        ...
