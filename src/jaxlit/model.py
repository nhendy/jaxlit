"""Models as a typed pair of pure functions.

A task never calls a linen module directly: it holds a `Model[ParamsT, InT,
OutT]`, so its input and output types are checked at every call site. Inputs
and outputs with more than one array are struct dataclasses (`FlowInput(x, t)`,
`PolicyOut(logits, value)`), never tuples or dicts.
"""

from typing import Protocol, cast

import attrs
import flax.linen as nn
import jax

from jaxlit.types import PRNGKey, Variables


class Model[ParamsT, InT, OutT](Protocol):
    """A typed pair of pure functions, `init` and `apply`, plus a summary table.

    `ParamsT` is what `init` returns and `apply` takes; `InT` and `OutT` are the
    model's input and output types.
    """

    def init(self, rng: PRNGKey, example: InT) -> ParamsT:
        """Fresh parameters.

        Args:
          rng: key for parameter initialization.
          example: an input; supplies shapes only.

        Returns:
          The initialized parameters.
        """
        ...

    def apply(self, params: ParamsT, x: InT, *, train: bool) -> OutT:
        """Run the model.

        Args:
          params: parameters from `init` or training.
          x: the input.
          train: whether this is a training forward pass (dropout, batch norm).

        Returns:
          The model's output.
        """
        ...

    def tabulate(self, example: InT, *, depth: int | None = 2) -> str:
        """A human-readable per-layer summary.

        Args:
          example: an input; supplies shapes only.
          depth: how many levels of submodules to expand; None for all.

        Returns:
          The rendered table.
        """
        ...


@attrs.frozen(kw_only=True)
class LinenModel[InT, OutT]:
    """`Model[Variables, InT, OutT]` over a linen module.

    The module's `__call__` must take `(x: InT, *, train: bool) -> OutT`; the
    type parameters are the caller's promise that it does, since linen's own
    signatures are untyped.
    """

    # The wrapped module; never called directly by tasks.
    module: nn.Module

    def init(self, rng: PRNGKey, example: InT) -> Variables:
        """Initialize the linen module's variables with `train=False`.

        Args:
          rng: key for parameter initialization.
          example: an input; supplies shapes only.

        Returns:
          The module's variable collections.
        """
        return self.module.init(rng, example, train=False)

    def apply(self, params: Variables, x: InT, *, train: bool) -> OutT:
        """Call the linen module.

        Args:
          params: the module's variable collections.
          x: the input, passed positionally to `__call__`.
          train: forwarded to `__call__` as `train=`.

        Returns:
          The module's output, cast to `OutT`.
        """
        return cast(OutT, self.module.apply(params, x, train=train))

    def tabulate(self, example: InT, *, depth: int | None = 2) -> str:
        """Flax's per-layer table: shapes, parameter counts, forward and backward FLOPs.

        The FLOPs come from XLA, per layer -- see `jaxlit.stats` for why the whole-step
        count is taken differently.

        Args:
          example: an input; supplies shapes only.
          depth: how many levels of submodules to expand; None for all.

        Returns:
          The table as plain text, 160 columns wide.
        """
        return self.module.tabulate(
            jax.random.key(0),
            example,
            train=False,
            depth=depth,
            compute_flops=True,
            compute_vjp_flops=True,
            console_kwargs={"width": 160, "force_terminal": False},
        )
