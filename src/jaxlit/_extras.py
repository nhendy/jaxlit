"""Imports of optional dependencies, with an error that names the extra to install.

A module that needs an extra imports it through `require` inside the function
that uses it, never at module top: `import jaxlit.writers` must work on a plain
`pip install jaxlit`, and only writing TensorBoard events needs `tensorboard`.
"""

import importlib
import importlib.util
from types import ModuleType


def require(module: str, *, extra: str) -> ModuleType:
    """Import `module`, or explain which jaxlit extra provides it.

    Args:
      module: dotted module name, e.g. `"wandb"`.
      extra: the jaxlit extra that installs it, e.g. `"wandb"`.

    Returns:
      The imported module.

    Raises:
      ImportError: if `module` is not installed; the message names the extra.
    """
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"{module.split('.')[0]} is not installed; install it with jaxlit[{extra}], "
            f'e.g. `uv add "jaxlit[{extra}]"`'
        ) from e


def available(module: str) -> bool:
    """Whether `module` can be imported, without importing it.

    Args:
      module: dotted top-level module name.

    Returns:
      True if it is installed.
    """
    return importlib.util.find_spec(module) is not None
