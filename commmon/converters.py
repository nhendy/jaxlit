"""attrs converters for config fields."""

from collections.abc import Sequence


def as_tuple[T](value: T | Sequence[T]) -> tuple[T, ...]:
    """One value, or a sequence of them, as a tuple.

    Args:
      value: a value or a list/tuple of values.

    Returns:
      The tuple.
    """
    if isinstance(value, list | tuple):
        return tuple(value)
    return (value,)  # pyright: ignore[reportReturnType]
