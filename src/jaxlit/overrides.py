"""`--set key=value`: change one field of a frozen attrs config by dotted path.

    apply(config, ["loop.num_steps=6000", "task.hidden=512,512"])

The value is parsed by the field's annotated type: `int`, `float`, `bool`,
`str`, `pathlib.Path`, an enum (by member name, any case), a tuple of those
(comma-separated; empty for `()`), or `None` where the type allows it. The
config is rebuilt with `attrs.evolve`, so every validator runs again.

Switching a tagged union to another choice (`AdamW` to `Sgd`) is not an
override: write a preset for it. Setting a field inside the current choice
works (`task.optim.optimizer.lr.value=3e-4`).
"""

import enum
import pathlib
import types
import typing
from collections.abc import Sequence
from typing import Any, TypeAliasType, TypeVar

import attrs

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def apply[ConfigT](config: ConfigT, assignments: Sequence[str]) -> ConfigT:
    """`config` with each `path=value` assignment applied, in order.

    Args:
      config: a frozen attrs config.
      assignments: `dotted.path=value` strings, as given to `--set`.

    Returns:
      The changed config; `config` itself is untouched.

    Raises:
      ValueError: if a path names no field, or a value does not parse as
        the field's type.
    """
    for assignment in assignments:
        path, sep, raw = assignment.partition("=")
        if not sep or not path:
            raise ValueError(f"--set {assignment!r}: expected path=value")
        config = _set(config, path.split("."), raw, path)
    return config


def _set(obj: Any, keys: list[str], raw: str, path: str) -> Any:
    """`obj` with the field at `keys` set from `raw`.

    Args:
      obj: an attrs instance.
      keys: the remaining path, first field first.
      raw: the value as typed.
      path: the whole path, for error messages.

    Returns:
      A new instance of `obj`'s class.

    Raises:
      ValueError: if a key names no field or the value does not parse.
    """
    cls = type(obj)
    if not attrs.has(cls):
        raise ValueError(f"--set {path}: {cls.__name__} has no fields to set")
    fields = {f.name: f for f in attrs.fields(cls) if f.init and f.alias == f.name}
    name, rest = keys[0], keys[1:]
    if name not in fields:
        raise ValueError(
            f"--set {path}: {cls.__name__} has no field {name!r}; "
            f"it has {', '.join(sorted(fields))}"
        )
    current = getattr(obj, name)
    if rest:
        value = _set(current, rest, raw, path)
    else:
        hint = typing.get_type_hints(cls).get(name, type(current))
        value = _parse(raw, hint, current, path)
    try:
        return attrs.evolve(obj, **{name: value})
    except (ValueError, TypeError) as e:
        if str(e).startswith("--set "):
            raise
        raise ValueError(f"--set {path}={raw}: {e}") from e


def _parse(raw: str, hint: Any, current: Any, path: str) -> Any:
    """`raw` as a value of type `hint`.

    Args:
      raw: the value as typed.
      hint: the field's annotation.
      current: the field's current value; its type stands in for a type
        parameter.
      path: the whole path, for error messages.

    Returns:
      The parsed value.

    Raises:
      ValueError: if `raw` does not parse, or `hint` is not a settable type.
    """
    if isinstance(hint, TypeAliasType):
        hint = hint.__value__
    if isinstance(hint, TypeVar):
        hint = type(current)
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (types.UnionType, typing.Union):
        choices = [a for a in args if a is not type(None)]
        if raw.lower() == "none" and len(choices) < len(args):
            return None
        if len(choices) == 1:
            return _parse(raw, choices[0], current, path)
        raise ValueError(
            f"--set {path}: a choice between {', '.join(map(_name, choices))}; "
            "pick another choice with a preset, or set a field inside it"
        )
    if origin is tuple:
        items = [s.strip() for s in raw.split(",")] if raw.strip() else []
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_parse(s, args[0], None, path) for s in items)
        if len(items) != len(args):
            raise ValueError(f"--set {path}: expected {len(args)} values")
        return tuple(_parse(s, a, None, path) for s, a in zip(items, args, strict=True))
    if origin is typing.Literal:
        for choice in args:
            if str(choice) == raw:
                return choice
        raise ValueError(f"--set {path}: one of {', '.join(map(str, args))}")
    if hint is bool:
        if raw.lower() in _TRUE:
            return True
        if raw.lower() in _FALSE:
            return False
        raise ValueError(f"--set {path}: expected true or false, not {raw!r}")
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        members = {m.name.lower(): m for m in hint}
        if raw.lower() in members:
            return members[raw.lower()]
        raise ValueError(
            f"--set {path}: one of {', '.join(m.name for m in hint)}, not {raw!r}"
        )
    if hint in (int, float, str):
        try:
            return hint(raw)
        except ValueError:
            raise ValueError(f"--set {path}: expected {hint.__name__}") from None
    if isinstance(hint, type) and issubclass(hint, pathlib.PurePath):
        return hint(raw)
    if isinstance(hint, type) and attrs.has(hint):
        raise ValueError(
            f"--set {path}: a nested config; set one of its fields instead"
        )
    raise ValueError(f"--set {path}: cannot set a field of type {_name(hint)}")


def _name(hint: Any) -> str:
    """A readable name for a type.

    Args:
      hint: a type or annotation.

    Returns:
      Its `__name__`, or its repr.
    """
    return getattr(hint, "__name__", repr(hint))
