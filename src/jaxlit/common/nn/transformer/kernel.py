"""Scaled dot-product attention over any leading dims, on a choice of kernels.

The shape names are those of `jaxlit.common.nn.transformer.attention`: `n_queries`, `n_keys`,
`n_heads` and `head_dim`.
"""

import enum
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from jaxlit.common.shapes import batched


class AttentionKernel(enum.Enum):
    """Which kernel computes attention (`fused_attention`)."""

    # XLA's softmax(QK^T)V: runs anywhere, any dtype.
    XLA = enum.auto()
    # cuDNN's fused flash attention: GPU only, bf16/fp16 only; never builds
    # the attention-weight tensor.
    CUDNN_FLASH = enum.auto()


@batched.check(
    "n_queries n_heads head_dim, n_keys n_heads head_dim, n_keys n_heads head_dim, "
    "n_heads! n_queries! n_keys!, ... -> n_queries n_heads head_dim"
)
def fused_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    mask: jax.Array,
    kernel: AttentionKernel,
) -> jax.Array:
    """`jax.nn.dot_product_attention` over any leading dims.

    Leading dims become the kernel's batch. A query with nothing to attend to gets zeros -- it is
    let attend to everything (so no softmax of an empty set), then zeroed.

    Args:
      query: `(n_queries, n_heads, head_dim)` queries.
      key: `(n_keys, n_heads, head_dim)` keys.
      value: `(n_keys, n_heads, head_dim)` values.
      mask: `(n_heads, n_queries, n_keys)`, or 1 for any of them; True = attend.
      kernel: which implementation runs.

    Returns:
      `(n_queries, n_heads, head_dim)` attended values.
    """
    *batch, n_queries, n_heads, head_dim = query.shape
    n_keys = key.shape[-3]
    mask = jnp.broadcast_to(mask, (*batch, n_heads, n_queries, n_keys))
    empty = ~mask.any(axis=-1, keepdims=True)
    mask = mask | empty
    match kernel:
        case AttentionKernel.XLA:
            implementation = "xla"
        case AttentionKernel.CUDNN_FLASH:
            implementation = "cudnn"
            # cuDNN takes a mask (as a bias) in training only for even sequence
            # lengths: pad with a dropped query / a masked-out key.
            query, key, value, mask = _pad_to_even(query, key, value, mask)
    padded_queries, padded_keys = query.shape[-3], key.shape[-3]
    out = jax.nn.dot_product_attention(
        query.reshape(-1, padded_queries, n_heads, head_dim),
        key.reshape(-1, padded_keys, n_heads, head_dim),
        value.reshape(-1, padded_keys, n_heads, head_dim),
        mask=mask.reshape(-1, n_heads, padded_queries, padded_keys),
        implementation=implementation,
    ).reshape(*batch, padded_queries, n_heads, head_dim)[..., :n_queries, :, :]
    # (..., n_heads, n_queries, 1) -> (..., n_queries, n_heads, 1)
    return jnp.where(jnp.swapaxes(empty, -2, -3), 0.0, out)


def _pad_to_even(
    query: jax.Array, key: jax.Array, value: jax.Array, mask: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pad the query and key sequence axes to even lengths. Padded keys are
    masked out; padded queries attend to the first key (their output is
    dropped).

    Args:
      query: `(n_queries, n_heads, head_dim)` queries.
      key: `(n_keys, n_heads, head_dim)` keys.
      value: `(n_keys, n_heads, head_dim)` values.
      mask: `(n_heads, n_queries, n_keys)` attention mask.

    Returns:
      `(query, key, value, mask)`, padded.
    """
    n_queries, n_keys = query.shape[-3], key.shape[-3]
    extra_queries, extra_keys = n_queries % 2, n_keys % 2

    def pad(x: jax.Array, axis: int, n: int) -> jax.Array:
        """Zero-pad one axis at its end.

        Args:
          x: the array.
          axis: the axis to pad.
          n: how many entries to add.

        Returns:
          The padded array.
        """
        widths = [(0, 0)] * x.ndim
        widths[axis] = (0, n)
        return jnp.pad(x, widths)

    query = pad(query, -3, extra_queries)
    key, value = pad(key, -3, extra_keys), pad(value, -3, extra_keys)
    mask = pad(pad(mask, -1, extra_keys), -2, extra_queries)
    if extra_queries:
        mask = mask.at[..., n_queries, 0].set(True)
    return query, key, value, mask


def flax_attention_fn(kernel: AttentionKernel) -> Callable[..., jax.Array]:
    """`fused_attention` as `nn.MultiHeadDotProductAttention(attention_fn=...)`.

    Args:
      kernel: which implementation runs.

    Returns:
      An `attention_fn` taking flax's arguments.
    """

    def attention_fn(
        query: jax.Array,
        key: jax.Array,
        value: jax.Array,
        bias: jax.Array | None = None,
        mask: jax.Array | None = None,
        **_: Any,
    ) -> jax.Array:
        """Attend with `fused_attention`.

        Args:
          query: `(n_queries, n_heads, head_dim)` queries.
          key: `(n_keys, n_heads, head_dim)` keys.
          value: `(n_keys, n_heads, head_dim)` values.
          bias: must be None.
          mask: flax's mask, True = attend; None attends to everything.
          **_: flax's other arguments (dropout, dtype, ...), ignored.

        Returns:
          `(n_queries, n_heads, head_dim)` attended values.
        """
        assert bias is None, "fused_attention takes masks, not biases"
        if mask is None:
            mask = jnp.ones((1, 1, 1), bool)
        return fused_attention(query, key, value, mask.astype(bool), kernel)

    return attention_fn
