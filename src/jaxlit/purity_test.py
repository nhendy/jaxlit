"""Enforces the two-kinds-of-type rule over `core/` and `tasks/`.

Every class defined in these packages must be one of:

* `@attrs.frozen` -- static (configs, tasks, hooks, callbacks);
* a frozen dataclass, i.e. `@flax.struct.dataclass` -- traced (states, metrics);
* an `enum.Enum`;
* a `typing.Protocol`;
* a linen `nn.Module` (frozen dataclasses already; linen's own contract);
* an exception: Python itself writes `__traceback__` on one as it is raised.

Anything else -- a plain class, a mutable dataclass, a NamedTuple, a TypedDict --
fails here.
"""

import dataclasses
import enum
import importlib
import inspect
import pathlib
import pkgutil
from typing import Protocol

import attrs
import flax.linen as nn
import pytest

import jaxlit

REPO = pathlib.Path(__file__).resolve().parents[2]
# (directory, module prefix): the training library, and the examples built on it.
PACKAGES = (
    (pathlib.Path(jaxlit.__file__).parent, "jaxlit"),
    (REPO / "examples", "examples"),
)
# Not the training library: model building blocks, shape checks, AV data and
# their helpers. They hold no tasks, states or callbacks.
OUTSIDE = (
    "jaxlit.av",
    "jaxlit.common",
    "jaxlit.testing.fixtures",
)


def _modules() -> list[str]:
    """Every non-test, non-entry-point module of the training library and examples.

    Returns:
      Dotted module names, sorted.
    """
    names = []
    for directory, prefix in PACKAGES:
        for info in pkgutil.walk_packages([str(directory)], prefix=f"{prefix}."):
            name = info.name
            if name.endswith(("_test", ".main")):
                continue
            if any(name == o or name.startswith(o + ".") for o in OUTSIDE):
                continue
            names.append(name)
    return sorted(names)


def _is_frozen_attrs(cls: type) -> bool:
    """Whether `cls` is an attrs class with frozen instances.

    Args:
      cls: any class.

    Returns:
      True for `@attrs.frozen` classes.
    """
    if not attrs.has(cls):
        return False
    # attrs installs this `__setattr__` on frozen classes and only on them.
    return getattr(cls.__setattr__, "__name__", "") == "_frozen_setattrs"


def _is_frozen_dataclass(cls: type) -> bool:
    """Whether `cls` is a frozen dataclass, as `flax.struct.dataclass` makes.

    Args:
      cls: any class.

    Returns:
      True for frozen dataclasses.
    """
    params = getattr(cls, "__dataclass_params__", None)
    return dataclasses.is_dataclass(cls) and params is not None and params.frozen


def _is_protocol(cls: type) -> bool:
    """Whether `cls` is a `typing.Protocol`.

    Args:
      cls: any class.

    Returns:
      True for protocols.
    """
    return Protocol in cls.__mro__[1:] or getattr(cls, "_is_protocol", False)


def violation(cls: type) -> str | None:
    """The qualified name of `cls` if it breaks the two-kinds-of-type rule.

    Args:
      cls: a class defined in a checked module.

    Returns:
      None if `cls` is allowed, else its qualified name.
    """
    if issubclass(cls, (enum.Enum, nn.Module, BaseException)) or _is_protocol(cls):
        return None
    if _is_frozen_attrs(cls) or _is_frozen_dataclass(cls):
        return None
    return f"{cls.__module__}.{cls.__qualname__}"


@pytest.mark.parametrize("module_name", _modules())
def test_every_class_is_frozen(module_name: str) -> None:
    """Every class a module defines is one of the allowed kinds.

    Args:
      module_name: the module to check.
    """
    module = importlib.import_module(module_name)
    defined = [
        obj
        for obj in vars(module).values()
        if inspect.isclass(obj) and obj.__module__ == module_name
    ]
    bad = [name for cls in defined if (name := violation(cls)) is not None]
    assert not bad, f"not attrs-frozen / struct dataclass / Enum / Protocol: {bad}"


def test_checker_rejects_plain_classes() -> None:
    """Plain and mutable classes are flagged; frozen attrs is not."""

    class Plain:
        """A plain class: not allowed."""

    @dataclasses.dataclass
    class Mutable:
        """A mutable dataclass: not allowed."""

        # Any field.
        x: int

    @attrs.define
    class MutableAttrs:
        """A mutable attrs class: not allowed."""

        # Any field.
        x: int

    @attrs.frozen
    class Frozen:
        """A frozen attrs class: allowed."""

        # Any field.
        x: int

    assert violation(Plain) is not None
    assert violation(Mutable) is not None
    assert violation(MutableAttrs) is not None
    assert violation(Frozen) is None
