"""Typed metric containers built from clu metrics.

A task's metrics are a `Metrics` subclass whose fields are clu `Metric`s:

    @struct.dataclass
    class MnistMetrics(Metrics):
        loss: clu_metrics.Average
        accuracy: clu_metrics.Accuracy

and are built by plain construction -- `MnistMetrics(loss=Average.from_model_output(
loss), ...)` -- never through clu's string-keyed `Collection.single_from_model_output
(**outputs)` or `Average.from_output("loss")`. Code reads a value as
`metrics.loss.compute()`, which the type checker follows.

We do not subclass `clu_metrics.Collection`: its positional `_reduction_counter`
field gets in the way of direct construction, and its `merge`/`compute` work
through name-keyed dicts. The helpers here do the same job by walking the pytree.

Field names become strings in exactly one place, `scalars`, at the logging
boundary.
"""

import dataclasses
from collections.abc import Iterator
from typing import Protocol, runtime_checkable

import jax
from clu import metrics as clu_metrics
from flax import struct


@runtime_checkable
class Labeled(Protocol):
    """A metric whose value is several named scalars rather than one.

    A grid of hit rates over radii and horizons, say. `scalars` names each as
    `<field>/<label>`.
    """

    def named_scalars(self) -> Iterator[tuple[str, float]]:
        """The metric's values, each with its label.

        Returns:
          `(label, value)` pairs; host side, forces a device sync.
        """
        ...


@struct.dataclass
class Metrics:
    """Base of every metrics container. Subclasses add clu `Metric` fields."""


def _is_metric(x: object) -> bool:
    """Whether `x` is a clu metric, to stop `jax.tree.map` descending into it.

    Args:
      x: any pytree node.

    Returns:
      True for a `clu_metrics.Metric`.
    """
    return isinstance(x, clu_metrics.Metric)


def merge[M: Metrics](a: M, b: M) -> M:
    """Field-wise `Metric.merge`. Works under jit and on host.

    Args:
      a: metrics of one set of examples or steps.
      b: metrics of another, same type as `a`.

    Returns:
      Metrics covering both.
    """
    return jax.tree.map(lambda x, y: x.merge(y), a, b, is_leaf=_is_metric)


def reduce_stacked[M: Metrics](m: M) -> M:
    """Merge a stack of metrics along the leading axis, e.g. the output of a scan.

    Args:
      m: metrics whose every leaf has a leading stack axis.

    Returns:
      One set of metrics with that axis merged away.
    """
    return jax.tree.map(lambda x: x.reduce(), m, is_leaf=_is_metric)


def scalars(m: Metrics, prefix: str = "") -> Iterator[tuple[str, float]]:
    """`(field name, value)` for every metric, recursing into nested containers.

    Host side only: forces a device sync. Nested containers are named
    `outer/inner`; `Labeled` metrics yield one scalar per label as
    `field/label`.

    Args:
      m: the metrics.
      prefix: prepended to every name.

    Yields:
      `(name, value)` pairs, in field order.
    """
    for field in dataclasses.fields(m):
        value = getattr(m, field.name)
        name = f"{prefix}{field.name}"
        if isinstance(value, Metrics):
            yield from scalars(value, prefix=f"{name}/")
        elif isinstance(value, Labeled):
            for label, v in value.named_scalars():
                yield f"{name}/{label}", v
        elif isinstance(value, clu_metrics.Metric):
            yield name, float(value.compute())
