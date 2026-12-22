"""Label what each weight dim means, so `jaxlit.distributed.Logical` can lay it out.

A layer wraps its initializers with `partitioned`; the training framework maps
the labels to mesh axes. Nothing here depends on the framework.
"""

import enum
from collections.abc import Callable
from typing import cast

import flax.linen as nn
import jax


def partitioned[**Ps](
    init: Callable[Ps, jax.Array], *axes: enum.Enum | None
) -> Callable[Ps, jax.Array]:
    """Annotate a Linen initializer with one logical axis (or None) per dim.

    Args:
      init: a Linen initializer.
      *axes: the logical axis of each dim of the initialized array; None for a
        dim that is never split.

    Returns:
      An initializer whose arrays carry the annotation, for `Logical` layouts.
    """
    names = tuple(None if a is None else a.value for a in axes)
    return cast(Callable[Ps, jax.Array], nn.with_logical_partitioning(init, names))
