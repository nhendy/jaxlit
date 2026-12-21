"""`jaxlit new`: write a working project, so nobody starts from a blank file.

    uvx --from git+https://github.com/nhendy/jaxlit jaxlit new my-project
    cd my-project
    uv run python -m my_project --preset=tiny --workdir=runs/first

The project trains a small regression on synthetic data out of the box, and
its test passes. Its pyproject pins the jaxlit release that wrote it.
"""

import argparse
import importlib.metadata
import importlib.resources
import keyword
import pathlib
import re
import sys
from collections.abc import Sequence

REPO = "https://github.com/nhendy/jaxlit"
# Template files end in this, so ruff, ty and pytest leave them alone here.
SUFFIX = ".tmpl"
# Files whose name changes on the way out.
RENAMES = {"gitignore": ".gitignore"}


def requirement(extras: Sequence[str] = ()) -> str:
    """The jaxlit requirement a new project pins: this release, from git.

    Args:
      extras: jaxlit extras to request.

    Returns:
      A PEP 508 requirement, e.g. `jaxlit[wandb] @ git+...@v0.2.0`.
    """
    version = importlib.metadata.version("jaxlit")
    name = f"jaxlit[{','.join(extras)}]" if extras else "jaxlit"
    return f"{name} @ git+{REPO}@v{version}"


def package_name(project: str) -> str:
    """The Python package for a project directory name: `my-project` -> `my_project`.

    Args:
      project: the project's directory name.

    Returns:
      A valid, non-keyword identifier.

    Raises:
      ValueError: if no identifier can be made from `project`.
    """
    name = re.sub(r"\W", "_", project.lower()).strip("_")
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"cannot name a Python package after {project!r}")
    return name


def new(directory: pathlib.Path, *, jaxlit: str | None = None) -> list[pathlib.Path]:
    """Write a new project into `directory`, which must not exist yet.

    Args:
      directory: where the project goes; its name names the package.
      jaxlit: the requirement to depend on jaxlit by, with no extras (e.g. a
        local path for development); defaults to this release from git.

    Returns:
      The files written, relative to `directory`.

    Raises:
      FileExistsError: if `directory` exists.
    """
    if directory.exists():
        raise FileExistsError(f"{directory} already exists")
    project = directory.name
    package = package_name(project)

    def pinned(extras: Sequence[str]) -> str:
        """The jaxlit requirement with `extras`.

        Args:
          extras: jaxlit extras.

        Returns:
          The requirement.
        """
        if jaxlit is None:
            return requirement(extras)
        name, sep, where = jaxlit.partition(" @ ")
        with_extras = f"{name}[{','.join(extras)}]" if extras else name
        return f"{with_extras}{sep}{where}"

    values = {
        "project": project,
        "package": package,
        "jaxlit": pinned(["tensorboard"]),
        "jaxlit_gpu": pinned(["gpu"]),
        "jaxlit_wandb": pinned(["wandb"]),
    }
    root = importlib.resources.files("jaxlit") / "templates" / "project"
    written = []
    for source, relative in _walk(root, pathlib.PurePosixPath()):
        *dirs, name = relative.parts
        dirs = [package if d == "package" else d for d in dirs]
        name = name.removesuffix(SUFFIX)
        target = directory.joinpath(*dirs, RENAMES.get(name, name))
        text = source.read_text()
        for key, value in values.items():
            text = text.replace("{{" + key + "}}", value)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        written.append(target.relative_to(directory))
    return sorted(written)


def _walk(
    node: importlib.resources.abc.Traversable, relative: pathlib.PurePosixPath
) -> list[tuple[importlib.resources.abc.Traversable, pathlib.PurePosixPath]]:
    """Every template file under `node`.

    Args:
      node: a template directory.
      relative: its path under the template root.

    Returns:
      `(file, path under the root)` pairs.
    """
    found = []
    for child in node.iterdir():
        path = relative / child.name
        if child.is_dir():
            if child.name != "__pycache__":
                found.extend(_walk(child, path))
        elif child.name.endswith(SUFFIX):
            found.append((child, path))
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """The `jaxlit` command.

    Args:
      argv: arguments; defaults to the command line.

    Returns:
      The exit status.
    """
    parser = argparse.ArgumentParser(prog="jaxlit")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("new", help="create a project that trains")
    create.add_argument("directory", type=pathlib.Path)
    create.add_argument(
        "--jaxlit",
        default=None,
        help="depend on jaxlit by this requirement instead of this release",
    )
    args = parser.parse_args(argv)
    try:
        files = new(args.directory, jaxlit=args.jaxlit)
    except (FileExistsError, ValueError) as e:
        print(f"jaxlit new: {e}", file=sys.stderr)
        return 1
    package = package_name(args.directory.name)
    print(f"Created {args.directory} ({len(files)} files). Next:\n")
    print(f"  cd {args.directory}")
    print(f"  uv run python -m {package} --preset=tiny --workdir=runs/first")
    return 0


if __name__ == "__main__":
    sys.exit(main())
