"""attrs converters for config fields."""

from collections.abc import Sequence
from typing import cast


def as_tuple[T](value: T | Sequence[T]) -> tuple[T, ...]:
    """One value, or a sequence of them, as a tuple.

    Args:
      value: a value or a list/tuple of values.

    Returns:
      The tuple.
    """
    if isinstance(value, list | tuple):
        return tuple(cast(Sequence[T], value))
    return (cast(T, value),)
