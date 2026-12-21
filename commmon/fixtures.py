"""Test fixture helpers."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import pytest


def parameterized_fixture(
    fn: Callable[[], Sequence[Any] | Mapping[Any, Any]] | None = None,
    /,
    *,
    scope: Literal["session", "package", "module", "class", "function"] = "function",
    name: str | None = None,
) -> Any:
    """Turn a collection-returning function into a fixture parametrized over it.

    Each element becomes one value of the fixture, so a test requesting it runs
    once per element. Return a sequence and each value is id'd by its index;
    return a mapping and each value is id'd by its key::

        @parameterized_fixture
        def mlp_config() -> list[MLPConfig]:
            return [MLPConfig(...), MLPConfig(...)]
        # -> test_thing[0], test_thing[1]

        @parameterized_fixture
        def mlp_config() -> dict[str, MLPConfig]:
            return {"wide": MLPConfig(...), "deep": MLPConfig(...)}
        # -> test_thing[wide], test_thing[deep]

    Any fixture that depends on the result inherits the fan-out.

    In both cases the parametrization is over ``range(len(values))`` rather than
    over the values themselves, and the element is recovered inside the fixture
    via ``request.param_index``. That keeps the values out of the generated ids:
    for a sequence pytest's IdMaker renders an int param as its own literal, so
    the index falls out with no ``ids=`` at all; for a mapping the keys are
    handed over as ``ids=`` instead.

    Args:
      fn: the collection-returning function, when used bare as
        `@parameterized_fixture`; omitted when called with keywords.
      scope: the fixture's pytest scope.
      name: the fixture's name; defaults to `fn`'s.

    Returns:
      The fixture, or, when `fn` is omitted, a decorator that makes one.

    Raises:
      ValueError: (at decoration) if `fn` returns no values.
    """

    def deco(fn: Callable[[], Sequence[Any] | Mapping[Any, Any]]) -> Any:
        """Build the fixture from `fn`'s values, calling `fn` once now.

        Args:
          fn: returns a sequence or mapping of fixture values.

        Returns:
          The pytest fixture.

        Raises:
          ValueError: if `fn` returns no values.
        """
        result = fn()
        if isinstance(result, Mapping):
            # Insertion order is the declaration order, so ids line up with values.
            ids: list[str] | None = [str(k) for k in result]
            values = list(result.values())
        else:
            ids, values = None, list(result)

        fn_name = getattr(fn, "__name__", repr(fn))
        if not values:
            # params=range(0) makes pytest silently *skip* every dependent test
            # rather than fail, which hides a broken generator behind a green run.
            raise ValueError(f"@parameterized_fixture: {fn_name}() returned no values")

        def _fixture(request: pytest.FixtureRequest) -> Any:
            """The value for the current parametrization.

            Args:
              request: pytest's request; its `param_index` picks the value.

            Returns:
              The element at that index.
            """
            # Set on the SubRequest pytest passes to a parametrized fixture.
            return values[request.param_index]  # ty: ignore[missing-attribute]

        _fixture.__name__ = fn_name
        _fixture.__doc__ = fn.__doc__
        return pytest.fixture(
            params=range(len(values)), ids=ids, scope=scope, name=name or fn_name
        )(_fixture)

    return deco if fn is None else deco(fn)
