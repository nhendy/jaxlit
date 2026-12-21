import jaxtyping as jt
import numpy as np
from etils import enp


def xnp_for(*arrays: jt.ArrayLike):
    """The array module backing `arrays` -- `numpy` or `jax.numpy`.

    Strict: every argument must be a numpy or jax array (numpy scalars such as
    `np.float32(1)` count), and every one is checked, even after a jax array
    has already decided the module. Python scalars, lists and other non-array
    values are rejected rather than silently treated as numpy, so a caller
    that forgot to convert an input fails loudly.

    Args:
      *arrays: numpy or jax arrays, in priority order.

    Returns:
      The module of the first non-numpy array, else `numpy`.

    Raises:
      TypeError: if any argument is not a numpy or jax array.
    """
    modules = [enp.lazy.get_xnp(array, strict=True) for array in arrays]
    return next((module for module in modules if module is not np), np)
