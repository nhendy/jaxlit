import pytest

from jaxlit._extras import available, require


def test_missing_module_names_the_extra() -> None:
    """A missing optional package fails with the extra that installs it."""
    with pytest.raises(ImportError, match=r"jaxlit\[wandb\]"):
        require("jaxlit_no_such_module", extra="wandb")


def test_present_module_is_returned() -> None:
    """An installed package is imported and returned."""
    assert require("json", extra="none").dumps([]) == "[]"


def test_available_does_not_import() -> None:
    """`available` answers for installed and missing packages alike."""
    assert available("json")
    assert not available("jaxlit_no_such_module")
