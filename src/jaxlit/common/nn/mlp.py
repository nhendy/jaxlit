import enum
from typing import Literal

import attrs
import flax.linen as nn
import jax
import jaxtyping as jt

from jaxlit.common.nn.partitioning import partitioned


@attrs.frozen
class MLPConfig:
    """The inside of an MLP. Whoever builds it decides the output size."""

    # Units of each hidden layer, in order; the output layer comes after them.
    # Empty: one linear map.
    hidden: tuple[int, ...]
    # Normalization between layers.
    norm: Literal["batch", "layer", "none"]
    # Activation between layers.
    activation: Literal["relu", "gelu", "linear"]

    def make(
        self,
        output_dim: int,
        *,
        dtype: jt.DTypeLike | None = None,
        logical_axes: tuple[enum.Enum | None, ...] | None = None,
    ) -> "MLP":
        """Build the MLP this config describes.

        Args:
          output_dim: units of the output layer.
          dtype: compute dtype of the layers; None for float32. Params stay
            float32 either way.
          logical_axes: what the input's features, each hidden layer's units and
            the output's features mean, for logical sharding rules
            (`jaxlit.common.nn.partitioning.partitioned`). None leaves the weights unlabelled.

        Returns:
          The module.
        """
        return MLP(self, output_dim, dtype=dtype, logical_axes=logical_axes)


def _labelled(
    init: nn.initializers.Initializer, *axes: enum.Enum | None
) -> nn.initializers.Initializer:
    """`partitioned`, but a weight without any label stays a plain array.

    Args:
      init: the initializer.
      *axes: the logical axis of each dim, or None.

    Returns:
      The initializer, labelled if there is a label.
    """
    return partitioned(init, *axes) if any(axes) else init


class MLP(nn.Module):
    """Dense layers with a norm and activation between them, none after the last.

    Without biases on the Dense layers when the norm is batch norm.
    """

    # Hidden layers, norm and activation.
    config: MLPConfig
    # Units of the output layer.
    output_dim: int
    # Compute dtype of the layers (params stay float32). A module attribute,
    # not a call argument: flax's `tabulate` traces call arguments as arrays.
    dtype: jt.DTypeLike | None = None
    # Sharding label of the input features, then of each layer's units, output included.
    logical_axes: tuple[enum.Enum | None, ...] | None = None

    @nn.compact
    def __call__(self, x: jax.Array, *, train: bool) -> jax.Array:
        """Apply the layers.

        Args:
          x: `(*n, d)` inputs.
          train: batch norm uses batch statistics (and updates its running ones)
            when True, the running averages when False.

        Returns:
          `(*n, output_dim)` outputs.

        Raises:
          ValueError: on an unknown norm or activation.
        """
        dtype = self.dtype
        units = (*self.config.hidden, self.output_dim)
        axes = self.logical_axes or (None,) * (len(units) + 1)
        for i, unit in enumerate(units):
            x = nn.Dense(
                features=unit,
                use_bias=self.config.norm != "batch",
                dtype=dtype,
                kernel_init=_labelled(
                    nn.initializers.lecun_normal(), axes[i], axes[i + 1]
                ),
                bias_init=_labelled(nn.initializers.zeros_init(), axes[i + 1]),
            )(x)
            if i != len(units) - 1:
                match self.config.norm:
                    case "batch":
                        x = nn.BatchNorm(use_running_average=not train, dtype=dtype)(x)
                    case "layer":
                        x = nn.LayerNorm(dtype=dtype)(x)
                    case "none":
                        pass
                    case _:
                        raise ValueError(f"Unknown norm {self.norm}")

                match self.config.activation:
                    case "relu":
                        x = nn.relu(x)
                    case "gelu":
                        x = nn.gelu(x)
                    case "linear":
                        pass
                    case _:
                        raise ValueError(f"Unknown activation {self.config.activation}")
        return x
