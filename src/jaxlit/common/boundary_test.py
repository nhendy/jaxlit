"""`jaxlit.common` stands alone: none of it imports the training framework."""

import ast
import pathlib

import pytest

import jaxlit.common

COMMON = pathlib.Path(jaxlit.common.__file__).parent
# Test helpers may come from anywhere; they ship with no library code.
ALLOWED = ("jaxlit.common", "jaxlit.testing.fixtures")


def _jaxlit_imports(path: pathlib.Path) -> list[str]:
    """Every `jaxlit...` module a file imports, at any depth.

    Args:
      path: a python file.

    Returns:
      The imported module names.
    """
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
            if node.module == "jaxlit":
                names.extend(f"jaxlit.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return [n for n in names if n == "jaxlit" or n.startswith("jaxlit.")]


def _allowed(module: str) -> bool:
    """Whether `common` may import `module`.

    Args:
      module: a dotted module name.

    Returns:
      True for `jaxlit.common` itself and test fixtures.
    """
    return any(module == a or module.startswith(a + ".") for a in ALLOWED)


@pytest.mark.parametrize(
    "path", sorted(COMMON.rglob("*.py")), ids=lambda p: str(p.relative_to(COMMON))
)
def test_imports_nothing_from_the_framework(path: pathlib.Path) -> None:
    """Each file under `jaxlit/common` imports only `jaxlit.common`.

    Args:
      path: one file of `jaxlit.common`.
    """
    outside = [m for m in _jaxlit_imports(path) if not _allowed(m)]
    assert not outside, f"{path.name} imports the framework: {outside}"


def test_the_check_catches_a_framework_import(tmp_path: pathlib.Path) -> None:
    """A file that reaches into the framework is caught, however it imports.

    Args:
      tmp_path: holds the offending file.
    """
    bad = tmp_path / "bad.py"
    bad.write_text("from jaxlit import loop\nimport jaxlit.task\n")
    assert [m for m in _jaxlit_imports(bad) if not _allowed(m)] == [
        "jaxlit",
        "jaxlit.loop",
        "jaxlit.task",
    ]
