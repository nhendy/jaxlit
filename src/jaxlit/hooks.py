"""In-jit step hooks: pure post-processing composed into the compiled train step.

A hook sees the state before and after a step plus the step's metrics, and
returns a new state and metrics. Because it runs inside `jit`/`scan`, it must
obey the same rules as `Task.train_step`. Host-side work (I/O) belongs in
`jaxlit.callbacks` instead.

Hooks reach into state through *lenses* -- typed getter/setter functions --
never through string paths, so a renamed field is a type error, not a silent
no-op.
"""

import abc
from collections.abc import Callable, Sequence

import attrs
import jax
from attrs import validators as v


@attrs.frozen(kw_only=True)
class StepHook[StateT, MetricsT](abc.ABC):
    """Pure post-processing of one train step, compiled into it.

    Must obey the same rules as `Task.train_step`: jit-safe, no side effects.
    """

    @abc.abstractmethod
    def __call__(
        self, before: StateT, after: StateT, metrics: MetricsT
    ) -> tuple[StateT, MetricsT]:
        """Transform the result of one train step.

        Args:
          before: the state the step started from.
          after: the state the step (and any earlier hooks) produced.
          metrics: the step's metrics.

        Returns:
          `(state, metrics)` to continue with.
        """
        ...


def with_hooks[StateT, BatchT, MetricsT](
    step: Callable[[StateT, BatchT], tuple[StateT, MetricsT]],
    hooks: Sequence[StepHook[StateT, MetricsT]],
) -> Callable[[StateT, BatchT], tuple[StateT, MetricsT]]:
    """`step` followed by each hook in order.

    Args:
      step: a train step.
      hooks: applied after `step`, each seeing the pre-step state and the
        previous hook's output.

    Returns:
      The composed train step.
    """
    hooks = tuple(hooks)

    def hooked(state: StateT, batch: BatchT) -> tuple[StateT, MetricsT]:
        """Run the step, then every hook.

        Args:
          state: the state before the step.
          batch: the step's batch.

        Returns:
          `(state, metrics)` after the step and all hooks.
        """
        after, metrics = step(state, batch)
        for hook in hooks:
            after, metrics = hook(state, after, metrics)
        return after, metrics

    return hooked


@attrs.frozen(kw_only=True)
class EmaHook[StateT, MetricsT, ParamsT](StepHook[StateT, MetricsT]):
    """Exponential moving average of params: `ema <- decay * ema + (1 - decay) * p`.

    Only for an average the task does not read: a hook is optional, and a task
    that evaluates or samples from its average must update it in its own train
    step, or a run without the hook would evaluate the initial weights.
    """

    # Weight of the old average per step.
    decay: float = attrs.field(validator=[v.ge(0.0), v.lt(1.0)])
    # Lens onto the trained params.
    params: Callable[[StateT], ParamsT]
    # Lens onto the average.
    get_ema: Callable[[StateT], ParamsT]
    # Writes a new average into the state.
    set_ema: Callable[[StateT, ParamsT], StateT]

    def __call__(
        self, before: StateT, after: StateT, metrics: MetricsT
    ) -> tuple[StateT, MetricsT]:
        """Fold the new params into the moving average.

        Args:
          before: the state the step started from.
          after: the state the step (and any earlier hooks) produced.
          metrics: the step's metrics.

        Returns:
          `(state, metrics)`: `after` with its EMA updated, and `metrics` unchanged.
        """
        d = self.decay
        ema = jax.tree.map(
            lambda e, p: d * e + (1.0 - d) * p, self.get_ema(after), self.params(after)
        )
        return self.set_ema(after, ema), metrics


@attrs.frozen(kw_only=True)
class NanGuardHook[StateT, MetricsT](StepHook[StateT, MetricsT]):
    """Drop a step whose loss is not finite: keep `before`, report the metrics.

    A dropped step does not advance the state's `step`, so the loop's counter and
    the state's can drift apart by the number of dropped steps.
    """

    # Reads the scalar loss from the step's metrics.
    loss: Callable[[MetricsT], jax.Array]

    def __call__(
        self, before: StateT, after: StateT, metrics: MetricsT
    ) -> tuple[StateT, MetricsT]:
        """Keep `after` if the loss is finite, else roll back to `before`.

        Args:
          before: the state the step started from.
          after: the state the step (and any earlier hooks) produced.
          metrics: the step's metrics.

        Returns:
          `(state, metrics)`: the kept state, and `metrics` unchanged so the bad
          loss is still logged.
        """
        finite = jax.numpy.isfinite(self.loss(metrics))
        state = jax.lax.cond(finite, lambda: after, lambda: before)
        return state, metrics
