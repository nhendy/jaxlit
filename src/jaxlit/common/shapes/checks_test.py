import eincheck
import numpy as np
import pytest

from jaxlit.common.shapes.checks import set_shape_checks, shape_checks_enabled


@eincheck.check_func("n 2 -> n")
def _norm(x: np.ndarray) -> np.ndarray:
    """Row norms, shape-checked as `n 2 -> n`.

    Args:
      x: `(n, 2)` points.

    Returns:
      `(n,)` norms.
    """
    return np.linalg.norm(x, axis=-1)


@pytest.fixture(autouse=True)
def restore() -> object:
    """Turn shape checks back on after each test.

    Yields:
      Nothing; the test runs at the yield.
    """
    yield
    set_shape_checks(True)


def test_off_skips_checks_and_on_restores_them() -> None:
    """Turning checks off skips them; on brings them back."""
    bad = np.zeros((4, 3))
    with pytest.raises(ValueError):
        _norm(bad)
    set_shape_checks(False)
    assert not shape_checks_enabled()
    _norm(bad)  # not checked
    set_shape_checks(True)
    with pytest.raises(ValueError):
        _norm(bad)


def test_setting_the_same_value_twice_is_a_no_op() -> None:
    """Repeating a setting keeps the switch consistent."""
    set_shape_checks(False)
    set_shape_checks(False)
    set_shape_checks(True)
    with pytest.raises(ValueError):
        _norm(np.zeros((4, 3)))
