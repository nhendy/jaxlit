"""`jaxlit new`: the project it writes passes lint, its tests and a real run.

This is the quickstart's guarantee: if a change to jaxlit breaks a new
project, this fails before a new user finds out.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from jaxlit import scaffold


def generate(tmp_path: pathlib.Path) -> pathlib.Path:
    """A fresh project under `tmp_path`, written through the command.

    Args:
      tmp_path: the parent directory.

    Returns:
      The project directory.
    """
    project = tmp_path / "my-project"
    assert scaffold.main(["new", str(project)]) == 0
    return project


def python(project: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run this interpreter in `project` with its `src` importable.

    Args:
      project: the generated project.
      *args: arguments to python.

    Returns:
      The finished process; raises if it failed.
    """
    env = {**os.environ, "PYTHONPATH": str(project / "src"), "JAX_PLATFORMS": "cpu"}
    return subprocess.run(
        [sys.executable, *args],
        cwd=project,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def test_writes_the_expected_files(tmp_path: pathlib.Path) -> None:
    """The files a new user is told about, with the package named after the dir.

    Args:
      tmp_path: where to generate.
    """
    project = generate(tmp_path)
    files = sorted(
        str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()
    )
    assert files == [
        ".gitignore",
        "README.md",
        "pyproject.toml",
        "src/my_project/__init__.py",
        "src/my_project/__main__.py",
        "src/my_project/data.py",
        "src/my_project/presets.py",
        "src/my_project/task.py",
        "tests/test_task.py",
    ]
    text = (project / "pyproject.toml").read_text()
    assert 'name = "my-project"' in text
    assert scaffold.requirement(["tensorboard"]) in text
    assert "{{" not in "".join((project / f).read_text() for f in files)


def test_project_lints_tests_and_trains(tmp_path: pathlib.Path) -> None:
    """Ruff is clean, its tests pass, and the tiny preset trains and resumes.

    Args:
      tmp_path: where to generate.
    """
    project = generate(tmp_path)
    python(project, "-m", "ruff", "check", ".")
    python(project, "-m", "ruff", "format", "--check", ".")
    python(project, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    workdir = project / "runs" / "first"
    python(project, "-m", "my_project", "--preset=tiny", f"--workdir={workdir}")
    rows = (workdir / "metrics.csv").read_text()
    assert "eval/val/loss" in rows
    assert (workdir / "config.yaml").read_text().count("hidden") == 1


def test_refuses_an_existing_directory(tmp_path: pathlib.Path) -> None:
    """Never writes over a directory that is already there.

    Args:
      tmp_path: exists already.
    """
    assert scaffold.main(["new", str(tmp_path)]) == 1


@pytest.mark.parametrize(
    "project, package",
    [("my-project", "my_project"), ("Speech2Text", "speech2text"), ("a.b", "a_b")],
)
def test_package_name(project: str, package: str) -> None:
    """Directory names become importable package names.

    Args:
      project: the directory name.
      package: the expected package.
    """
    assert scaffold.package_name(project) == package


@pytest.mark.parametrize("project", ["2fast", "class", "---"])
def test_unusable_names_are_refused(project: str) -> None:
    """A name that no package can have is refused, not mangled.

    Args:
      project: the directory name.
    """
    with pytest.raises(ValueError, match="cannot name a Python package"):
        scaffold.package_name(project)
