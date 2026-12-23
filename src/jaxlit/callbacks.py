"""Host-side callbacks: everything with a side effect.

A callback is a frozen description of what to do; whatever it accumulates
lives in an explicit `CbStateT` threaded through the loop, so the callback
object itself never mutates. The resources it writes to (metric writers,
checkpoint managers) are passed in as fields: that is the impure edge.

Each loop iteration runs `steps_per_call` train steps and then calls, for each
callback:

* `observe` -- always. Cheap accumulation, e.g. merging metrics.
* `fire` -- when the callback's `Trigger` says so. The expensive part: write
  logs, save, evaluate, decide to stop.
"""

import abc
import contextlib
import enum
import signal
import threading
import time
from collections.abc import Callable, Generator, Iterable
from typing import Any, cast

import attrs
import jax
import numpy as np
import optax
import orbax.checkpoint as ocp
from absl import logging
from attrs import validators as v

from jaxlit import metrics as metrics_lib
from jaxlit import stats
from jaxlit.distributed import EvalBatch, Partitioner
from jaxlit.metrics import Metrics
from jaxlit.state import Stepped
from jaxlit.stats import ModelSummary
from jaxlit.task import Task
from jaxlit.types import jit
from jaxlit.writers import MetricWriter


class Control(enum.Enum):
    """A callback's verdict after firing: keep training or stop the loop."""

    CONTINUE = enum.auto()
    STOP = enum.auto()


class Split(enum.Enum):
    """Which stream a logged scalar belongs to; its value prefixes the name."""

    TRAIN = "train"
    EVAL = "eval"


class Direction(enum.Enum):
    """Whether `EarlyStop`'s monitored value should go down or up."""

    MINIMIZE = enum.auto()
    MAXIMIZE = enum.auto()


@attrs.frozen(kw_only=True)
class Every:
    """Fire whenever the step crosses a multiple of `n`.

    With `and_at_end`, also after the last step (once, even if it is a multiple),
    wherever the run ends; see `AtEnd`.
    """

    # Fire every `n` steps.
    n: int = attrs.field(validator=v.gt(0))
    # Also fire after the last step.
    and_at_end: bool = False


@attrs.frozen(kw_only=True)
class AtEnd:
    """Fire once, after the last step.

    That is the end of the step budget, or wherever the run stops before it: a
    callback's STOP, a SIGTERM, or the train data running out.
    """


type Trigger = Every | AtEnd


def fires(trigger: Trigger, *, before: int, after: int, final: bool) -> bool:
    """Whether `trigger` fires for a loop iteration that took steps `before -> after`.

    Crossing rather than divisibility, so `Every(100)` still fires once per
    hundred steps when `steps_per_call` does not divide 100.

    Args:
      trigger: when the callback wants to fire.
      before: the step count before the iteration.
      after: the step count after it.
      final: whether this is the loop's last iteration.

    Returns:
      True if the callback should fire now.
    """
    match trigger:
        case Every(n=n, and_at_end=and_at_end):
            return before // n != after // n or (and_at_end and final)
        case AtEnd():
            return final


@attrs.frozen(kw_only=True)
class StepEvent[StateT, MetricsT]:
    """What a callback sees after a loop iteration. Host side, never traced."""

    # Train batches used so far, across resumes: where the data continues.
    step: int
    # The train state after this iteration.
    state: StateT
    # Train steps run in this iteration (`steps_per_call`).
    num_steps: int
    # Merged over those steps.
    metrics: MetricsT
    # Whether this is the loop's last iteration. When a run ends early, that is
    # known only afterwards: callbacks that run at the end then fire once more,
    # with this set.
    final: bool
    # Params and FLOPs per step, measured once when `fit` starts.
    summary: ModelSummary | None = None
    # Wall time this iteration spent waiting on the train data iterator...
    data_seconds: float = 0.0
    # ...and stacking that chunk and copying it to the devices.
    prep_seconds: float = 0.0


@attrs.frozen(kw_only=True)
class Callback[StateT, MetricsT, CbStateT](abc.ABC):
    """A frozen description of a host-side side effect, run between compiled calls.

    Whatever it accumulates lives in the `CbStateT` the loop threads through
    `begin`, `observe`, `fire` and `end`; the callback object never mutates.
    """

    # When `fire` runs; `observe` runs every iteration.
    trigger: Trigger

    @abc.abstractmethod
    def begin(self, state: StateT) -> CbStateT:
        """Initial callback state, once before the first step.

        Args:
          state: the train state the loop starts (or resumes) from.

        Returns:
          The callback's initial state.
        """
        ...

    def observe(self, cb: CbStateT, event: StepEvent[StateT, MetricsT]) -> CbStateT:
        """Cheap per-iteration accumulation; runs after every loop iteration.

        The default keeps `cb` unchanged.

        Args:
          cb: this callback's state from `begin` or the previous call.
          event: the loop iteration just finished.

        Returns:
          The updated callback state.
        """
        return cb

    @abc.abstractmethod
    def fire(
        self, cb: CbStateT, event: StepEvent[StateT, MetricsT]
    ) -> tuple[CbStateT, Control]:
        """The expensive part -- log, save, evaluate, decide to stop -- when `trigger` fires.

        Runs after `observe` in the same iteration.

        Args:
          cb: this callback's state from `begin` or the previous call.
          event: the loop iteration that triggered the firing.

        Returns:
          `(cb, control)`: the updated callback state and whether to keep training.
        """
        ...

    def end(self, cb: CbStateT, state: StateT) -> None:
        """Final cleanup after the loop exits, however it exits normally.

        The default does nothing.

        Args:
          cb: this callback's state from `begin` or the previous call.
          state: the final train state.
        """
        return


# --- Logging -----------------------------------------------------------------


@attrs.frozen(kw_only=True)
class LogState[MetricsT]:
    """`LogMetrics`'s accumulation between firings."""

    # Train metrics merged since the previous firing; None right after one.
    pending: MetricsT | None
    # Train steps since the previous firing.
    steps: int
    # `time.perf_counter()` at the previous firing, or at `begin`.
    since: float
    # `time.perf_counter()` at `begin`.
    started: float
    # Of the wall time since `since`, how much `fit` spent waiting for data...
    data_seconds: float = 0.0
    # ...and preparing it (stack + host-to-device copy).
    prep_seconds: float = 0.0
    # Whether the run's constant `model/*` scalars have been written yet.
    reported: bool = False


@attrs.frozen(kw_only=True)
class LogMetrics[StateT, MetricsT: Metrics](
    Callback[StateT, MetricsT, LogState[MetricsT]]
):
    """Merge train metrics between firings, then write their mean."""

    # Where the scalars go.
    writer: MetricWriter
    # Logged as train/learning_rate when set: `OptimConfig.schedule()`. Read at
    # the step count, so only right where one train step is one optimizer
    # update (not PPO, which updates per minibatch).
    learning_rate: optax.Schedule | None = None

    # Global environment transitions collected by one train step, when applicable.
    transitions_per_step: int | None = attrs.field(
        default=None, validator=v.optional(v.gt(0))
    )

    def begin(self, state: StateT) -> LogState[MetricsT]:
        """Start the clocks, with nothing accumulated yet.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          An empty `LogState` timed from now.
        """
        now = time.perf_counter()
        return LogState(pending=None, steps=0, since=now, started=now)

    def observe(
        self, cb: LogState[MetricsT], event: StepEvent[StateT, MetricsT]
    ) -> LogState[MetricsT]:
        """Merge this iteration's metrics, step count and input timings into `cb`.

        Args:
          cb: this callback's state from `begin` or the previous call.
          event: the loop iteration just finished.

        Returns:
          `cb` with the iteration folded in.
        """
        pending = (
            event.metrics
            if cb.pending is None
            else metrics_lib.merge(cb.pending, event.metrics)
        )
        return attrs.evolve(
            cb,
            pending=pending,
            steps=cb.steps + event.num_steps,
            data_seconds=cb.data_seconds + event.data_seconds,
            prep_seconds=cb.prep_seconds + event.prep_seconds,
        )

    def fire(
        self, cb: LogState[MetricsT], event: StepEvent[StateT, MetricsT]
    ) -> tuple[LogState[MetricsT], Control]:
        """Write the merged train metrics and throughput, then reset the accumulation.

        Blocks on the state and pending metrics before reading the clock, so the
        timings cover finished device work. Writes `train/*` scalars (metrics,
        steps/s, input-wait and host-prep fractions, device memory, optional
        transitions/s, learning rate, TFLOP/s and HBM bandwidth), plus the
        constant `model/*` scalars on the first firing with a summary. Flushes the
        writer.

        Args:
          cb: this callback's state from `begin` or the previous call. Must hold metrics: `observe` runs first.
          event: the loop iteration that triggered the firing.

        Returns:
          `(cb, control)`: a fresh `LogState` timed from now, and always
          `Control.CONTINUE`.
        """
        assert cb.pending is not None, "observe runs before fire"
        prefix = f"{Split.TRAIN.value}/"
        # Drain asynchronous work only at log boundaries, before reading the clock.
        jax.block_until_ready((event.state, cb.pending))
        now = time.perf_counter()
        elapsed = now - cb.since
        steps_per_sec = cb.steps / elapsed
        scalars = [
            *metrics_lib.scalars(cb.pending, prefix=prefix),
            (f"{prefix}steps_per_sec", steps_per_sec),
            # Device work is dispatched asynchronously, so time the loop spends
            # blocked on the data iterator is time the accelerator can idle.
            # Near 1: input-bound -- more workers, or less per-example work.
            (f"{prefix}input_wait_frac", cb.data_seconds / elapsed),
            # Host time turning the chunk into device arrays. High with low
            # input_wait: the batches are too big to ship, not too slow to make.
            (f"{prefix}host_prep_frac", cb.prep_seconds / elapsed),
            *stats.device_memory(),
        ]
        if self.transitions_per_step is not None:
            scalars.extend(
                [
                    (
                        f"{prefix}transitions_per_sec",
                        steps_per_sec * self.transitions_per_step,
                    ),
                    (f"{prefix}elapsed_seconds", now - cb.started),
                ]
            )
        if self.learning_rate is not None:
            lr = self.learning_rate(event.step)
            scalars.append((f"{prefix}learning_rate", float(np.asarray(lr))))
        if event.summary is not None:
            flops = event.summary.flops.per_step
            # Achieved model FLOP/s, whole job. Divide by a device's peak for MFU.
            scalars.append(
                (f"{prefix}model_tflops_per_sec", flops * steps_per_sec / 1e12)
            )
            if event.summary.bytes_per_step is not None:
                # Achieved memory bandwidth per device; over the device's peak,
                # how close the step is to bandwidth-bound. Low utilization
                # with a busy GPU: launch overhead or latency, not bandwidth.
                gb_per_sec = event.summary.bytes_per_step * steps_per_sec / 1e9
                scalars.append((f"{prefix}hbm_gb_per_sec", gb_per_sec))
                peak = stats.peak_bandwidth(jax.local_devices()[0].device_kind)
                if peak is not None:
                    scalars.append((f"{prefix}hbm_utilization", gb_per_sec / peak))
            if not cb.reported:
                scalars.extend(_summary_scalars(event.summary))
        self.writer.write_scalars(event.step, scalars)
        # Per firing, so file-tailing readers (TensorBoard, mlcompare) see a live run.
        self.writer.flush()
        reported = cb.reported or event.summary is not None
        return (
            LogState(
                pending=None, steps=0, since=now, started=cb.started, reported=reported
            ),
            Control.CONTINUE,
        )

    def end(self, cb: LogState[MetricsT], state: StateT) -> None:
        """Flush the writer.

        Args:
          cb: this callback's state from `begin` or the previous call. Unused.
          state: the final train state; unused.
        """
        self.writer.flush()


def _summary_scalars(summary: ModelSummary) -> list[tuple[str, float]]:
    """Constants of the run, written once so they land in W&B and the CSV.

    Args:
      summary: the model summary `fit` measured at start.

    Returns:
      `model/*` `(name, value)` pairs; optional parts are omitted when unknown.
    """
    out = [("model/flops_per_step", summary.flops.per_step)]
    if summary.flops.per_example is not None:
        out.append(("model/flops_per_example", summary.flops.per_example))
    if summary.params is not None:
        out.append(("model/params", float(summary.params.count)))
    if summary.bytes_per_step is not None:
        out.append(("model/bytes_per_step", summary.bytes_per_step))
    return out


@attrs.frozen(kw_only=True)
class DataProgress[StateT, MetricsT](Callback[StateT, MetricsT, None]):
    """How much of the data the run uses, relative to the whole dataset.

    Per firing:
      data/epochs: passes over the training set so far.
      data/train_coverage: fraction of the training set seen at least once
        (reaches 1 at the end of the first epoch; shuffling is a permutation).
    Constants, written every firing so they sit next to the progress:
      data/train_fraction: training set / training pool (below 1 when eval
        shards are carved out of the training directory).
      data/eval_fraction: eval set / the pool it is drawn from.
    Raw counts ride along under data/*_examples.
    """

    # Where the scalars go.
    writer: MetricWriter
    # Examples per train step, across every process.
    global_batch_size: int = attrs.field(validator=v.gt(0))
    # Examples in the training set.
    train_examples: int = attrs.field(validator=v.gt(0))
    # Every example the training set could have been: the full train split.
    train_pool: int = attrs.field(validator=v.gt(0))
    # Examples in the eval set.
    eval_examples: int = attrs.field(validator=v.ge(0))
    # What the eval examples are drawn from (e.g. all of a validation split).
    eval_pool: int = attrs.field(validator=v.gt(0))

    def begin(self, state: StateT) -> None:
        """No state to keep.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          None.
        """
        return

    def fire(
        self, cb: None, event: StepEvent[StateT, MetricsT]
    ) -> tuple[None, Control]:
        """Write the `data/*` progress and size scalars at `event.step`.

        Args:
          cb: unused; always None.
          event: the loop iteration that triggered the firing.

        Returns:
          `(None, Control.CONTINUE)`.
        """
        seen = event.step * self.global_batch_size
        self.writer.write_scalars(
            event.step,
            [
                ("data/epochs", seen / self.train_examples),
                ("data/train_coverage", min(seen / self.train_examples, 1.0)),
                ("data/train_fraction", self.train_examples / self.train_pool),
                ("data/eval_fraction", self.eval_examples / self.eval_pool),
                ("data/train_examples_seen", float(seen)),
                ("data/train_examples", float(self.train_examples)),
                ("data/eval_examples", float(self.eval_examples)),
            ],
        )
        return None, Control.CONTINUE


# --- Evaluation --------------------------------------------------------------


type EvalStep[StateT, BatchT, EvalMetricsT] = Callable[
    [StateT, EvalBatch[BatchT]], EvalMetricsT
]


def compile_eval[StateT: Stepped, BatchT, EvalMetricsT: Metrics](
    task: Task[StateT, BatchT, Any, EvalMetricsT], partitioner: Partitioner
) -> EvalStep[StateT, BatchT, EvalMetricsT]:
    """`task.eval_step` jitted, with metrics returned replicated.

    Args:
      task: supplies `eval_step`.
      partitioner: the mesh; metrics come back replicated over it.

    Returns:
      A compiled `(state, EvalBatch) -> metrics` function.
    """

    def step(state: StateT, batch: EvalBatch[BatchT]) -> EvalMetricsT:
        """Unpack an `EvalBatch` into `eval_step`'s batch and mask.

        Args:
          state: the state to evaluate.
          batch: a padded global batch and its validity mask.

        Returns:
          The batch's eval metrics.
        """
        return task.eval_step(state, batch.batch, batch.mask)

    return jit(step, out_shardings=partitioner.replicated)


def evaluate[StateT: Stepped, BatchT, EvalMetricsT: Metrics](
    task: Task[StateT, BatchT, Any, EvalMetricsT],
    state: StateT,
    batches: Iterable[BatchT],
    *,
    partitioner: Partitioner | None = None,
    eval_step: EvalStep[StateT, BatchT, EvalMetricsT] | None = None,
) -> EvalMetricsT:
    """Merged eval metrics over every batch of a finite iterable.

    `batches` are process-local; see `Partitioner.eval_batches` for how they
    are padded and kept in lockstep across processes.

    Args:
      task: supplies `eval_step`.
      state: the state to evaluate; not modified.
      batches: this process's eval batches; iterated once.
      partitioner: the mesh `state` lives on. Defaults to every device.
      eval_step: a step from `compile_eval`, to reuse its compilation. Defaults
        to compiling one now.

    Returns:
      The metrics merged over all batches.

    Raises:
      ValueError: if `batches` is empty.
    """
    partitioner = Partitioner.create() if partitioner is None else partitioner
    step = compile_eval(task, partitioner) if eval_step is None else eval_step
    total: EvalMetricsT | None = None
    for batch in partitioner.eval_batches(batches):
        m = step(state, batch)
        total = m if total is None else metrics_lib.merge(total, m)
    if total is None:
        raise ValueError("evaluate got no batches")
    return total


@attrs.frozen(kw_only=True)
class EvalState[EvalMetricsT]:
    """`Evaluate`'s state: the latest result."""

    # Metrics of the most recent firing; None before the first.
    last: EvalMetricsT | None


@attrs.frozen(kw_only=True)
class Evaluate[StateT: Stepped, BatchT, MetricsT, EvalMetricsT: Metrics](
    Callback[StateT, MetricsT, EvalState[EvalMetricsT]]
):
    """Run `task.eval_step` over `batches` and log the result.

    `batches` is iterated afresh on every firing, so it must be re-iterable (a
    tuple, a Grain dataset) -- not a generator.
    """

    # Supplies `eval_step`.
    task: Task[StateT, BatchT, MetricsT, EvalMetricsT]
    # Process-local eval batches; re-iterated on every firing.
    batches: Iterable[BatchT]
    # Where the scalars go.
    writer: MetricWriter
    # Must be the one `fit` trains on.
    partitioner: Partitioner = attrs.field(factory=Partitioner.create)
    # Logs under `eval/<name>/` when set, else `eval/`; tells eval sets apart.
    name: str | None = None
    # Compiled once, at construction.
    eval_step: EvalStep[StateT, BatchT, EvalMetricsT] = attrs.field(
        init=False,
        default=attrs.Factory(
            lambda self: compile_eval(self.task, self.partitioner), takes_self=True
        ),
    )

    def begin(self, state: StateT) -> EvalState[EvalMetricsT]:
        """Start with no result.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          An `EvalState` with no result.
        """
        return EvalState(last=None)

    def fire(
        self, cb: EvalState[EvalMetricsT], event: StepEvent[StateT, MetricsT]
    ) -> tuple[EvalState[EvalMetricsT], Control]:
        """Evaluate `event.state` over `batches` and write `eval/*` scalars.

        Flushes the writer.

        Args:
          cb: this callback's state from `begin` or the previous call. Unused.
          event: the loop iteration that triggered the firing.

        Returns:
          `(cb, control)`: the state holding this result, and always
          `Control.CONTINUE`.
        """
        result = evaluate(
            self.task,
            event.state,
            self.batches,
            partitioner=self.partitioner,
            eval_step=self.eval_step,
        )
        prefix = f"{Split.EVAL.value}/" + ("" if self.name is None else f"{self.name}/")
        self.writer.write_scalars(
            event.step, metrics_lib.scalars(result, prefix=prefix)
        )
        self.writer.flush()
        return EvalState(last=result), Control.CONTINUE

    def end(self, cb: EvalState[EvalMetricsT], state: StateT) -> None:
        """Flush the writer.

        Args:
          cb: this callback's state from `begin` or the previous call. Unused.
          state: the final train state; unused.
        """
        self.writer.flush()


# --- Early stopping ----------------------------------------------------------


@attrs.frozen(kw_only=True)
class StopState:
    """`EarlyStop`'s state: the best value so far and the firings since."""

    # Best monitored value so far; None before the first firing.
    best: float | None
    # Consecutive firings without an improvement.
    bad_firings: int


@attrs.frozen(kw_only=True)
class EarlyStop[StateT, MetricsT](Callback[StateT, MetricsT, StopState]):
    """Stop after `patience` firings without improving `monitor`.

    `monitor` is a lens onto the metrics -- `lambda m: m.loss.compute()` -- not a
    metric name.
    """

    # Reads the value to watch from the train metrics.
    monitor: Callable[[MetricsT], jax.Array]
    # Whether lower or higher is better.
    direction: Direction
    # Bad firings in a row that stop training.
    patience: int = attrs.field(validator=v.gt(0))
    # How much better than the best a value must be to count.
    min_delta: float = attrs.field(default=0.0, validator=v.ge(0.0))

    def begin(self, state: StateT) -> StopState:
        """Start with no best value.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          A `StopState` with no best value and no bad firings.
        """
        return StopState(best=None, bad_firings=0)

    def fire(
        self, cb: StopState, event: StepEvent[StateT, MetricsT]
    ) -> tuple[StopState, Control]:
        """Compare the monitored value with the best so far.

        An improvement must beat the best by more than `min_delta`; it resets the
        count of bad firings.

        Args:
          cb: this callback's state from `begin` or the previous call.
          event: the loop iteration that triggered the firing; its train metrics
            are read through `monitor`.

        Returns:
          `(cb, control)`: the updated best and bad-firing count, and
          `Control.STOP` once `patience` bad firings in a row are reached.
        """
        value = float(self.monitor(event.metrics))
        sign = 1.0 if self.direction is Direction.MINIMIZE else -1.0
        if cb.best is None or sign * (cb.best - value) > self.min_delta:
            return StopState(best=value, bad_firings=0), Control.CONTINUE
        bad = cb.bad_firings + 1
        control = Control.STOP if bad >= self.patience else Control.CONTINUE
        return StopState(best=cb.best, bad_firings=bad), control


# --- Stopping on a signal ----------------------------------------------------


@attrs.frozen(kw_only=True)
class StopOnSignal[StateT, MetricsT](Callback[StateT, MetricsT, None]):
    """Stop training when the process is told to exit, so the run is saved first.

    Machines are taken back with a SIGTERM and a short grace period. While
    `listening`, the signal only sets `received`; the next firing then stops
    the loop, on every process (`fit` spreads a STOP), and the callbacks that
    run at the end save the state. `jaxlit.run.run` adds one to every run.
    """

    # Fires every iteration: a grace period may be only seconds.
    trigger: Trigger = Every(n=1)
    # The signal to stop on.
    signum: signal.Signals = signal.SIGTERM
    # Set once the signal has arrived.
    received: threading.Event = attrs.field(factory=threading.Event, eq=False)

    @contextlib.contextmanager
    def listening(self) -> Generator[None]:
        """Catch the signal inside the block; restore the old handler after it.

        Python only lets the main thread handle signals. On any other (a Ray
        worker's, say) this does nothing, and the launcher's own handling stands.

        Yields:
          Once, with the handler in place.
        """
        if threading.current_thread() is not threading.main_thread():
            logging.info("not on the main thread: %s is not handled", self.signum.name)
            yield
            return

        def note(signum: int, frame: object) -> None:
            """Remember the signal; the loop acts on it between steps.

            Args:
              signum: the signal; unused.
              frame: the interrupted frame; unused.
            """
            del signum, frame
            self.received.set()

        previous = signal.signal(self.signum, note)
        try:
            yield
        finally:
            signal.signal(self.signum, previous)

    def begin(self, state: StateT) -> None:
        """No state to keep.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          None.
        """
        return

    def fire(
        self, cb: None, event: StepEvent[StateT, MetricsT]
    ) -> tuple[None, Control]:
        """Vote to stop once the signal has arrived.

        Args:
          cb: unused; always None.
          event: the loop iteration that triggered the firing.

        Returns:
          `(None, control)`: STOP after the signal, else CONTINUE.
        """
        if not self.received.is_set():
            return None, Control.CONTINUE
        logging.info("%s received at step %d: stopping", self.signum.name, event.step)
        return None, Control.STOP


# --- Checkpointing -----------------------------------------------------------


@attrs.frozen(kw_only=True)
class Checkpoint[StateT, MetricsT](Callback[StateT, MetricsT, None]):
    """Save the full state with orbax. Restore with `restore_latest`."""

    # Orbax manager of the checkpoint directory.
    manager: ocp.CheckpointManager

    def begin(self, state: StateT) -> None:
        """No state to keep.

        Args:
          state: the train state the loop starts from; unused.

        Returns:
          None.
        """
        return

    def fire(
        self, cb: None, event: StepEvent[StateT, MetricsT]
    ) -> tuple[None, Control]:
        """Save `event.state` at `event.step`; orbax writes it asynchronously.

        Args:
          cb: unused; always None.
          event: the loop iteration that triggered the firing.

        Returns:
          `(None, Control.CONTINUE)`.
        """
        self.manager.save(event.step, args=ocp.args.StandardSave(event.state))
        return None, Control.CONTINUE

    def end(self, cb: None, state: StateT) -> None:
        """Wait for any in-flight save to finish.

        Args:
          cb: unused; always None.
          state: the final train state; unused.
        """
        self.manager.wait_until_finished()


def restore_latest[StateT](
    manager: ocp.CheckpointManager, abstract: StateT
) -> StateT | None:
    """The latest checkpoint, shaped like `abstract`, or None if there is none.

    `abstract` is typically `Partitioner.abstract_state(task.init, rng, example,
    sharding)`: its leaves carry shardings, so each process restores only its
    own shards, straight into the layout `fit` trains in.

    Args:
      manager: the checkpoint directory's manager.
      abstract: shapes, dtypes and shardings to restore into.

    Returns:
      The restored state, or None if `manager` has no checkpoint.
    """
    step = manager.latest_step()
    if step is None:
        return None
    return cast(StateT, manager.restore(step, args=ocp.args.StandardRestore(abstract)))
