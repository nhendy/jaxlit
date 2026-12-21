"""Import every module of an installed jaxlit, as a user would get it.

CI runs this against the built wheel in a fresh venv, outside the repo, so a
module that imports something the wheel does not ship or declare fails here
instead of on a user's machine. Two installs, two modes:

    uv build
    uv venv /tmp/core && uv pip install --python /tmp/core dist/*.whl
    /tmp/core/bin/python -I scripts/check_wheel.py core

    uv venv /tmp/all && uv pip install --python /tmp/all "$(ls dist/*.whl)[all]"
    /tmp/all/bin/python -I scripts/check_wheel.py all

`core` also checks that the heavy optional packages really are absent, so the
plain install stays light.
"""

import importlib
import importlib.util
import pathlib
import pkgutil
import sys

import jaxlit

# Modules that need an extra, by name prefix. Skipped in `core` mode.
NEEDS_EXTRA = (
    "jaxlit.av",  # av, viz
    "jaxlit.testing.fixtures",  # testing
)
# Never importable from a wheel: imports WOMD protobuf stubs that are
# generated locally, not shipped.
NEVER = {"jaxlit.av.sources.womd"}
# Packages that only extras install; a plain install must not pull them in.
OPTIONAL = ("tensorboard", "wandb", "grain", "pyarrow", "plotly", "pytest")


def _needs_extra(name: str) -> bool:
    """Whether module `name` needs an extra to import.

    Args:
      name: dotted module name.

    Returns:
      True if it is, or is under, one of `NEEDS_EXTRA`.
    """
    return any(name == p or name.startswith(p + ".") for p in NEEDS_EXTRA)


def main() -> None:
    """Import each module; exit non-zero on any failure."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in ("core", "all"):
        sys.exit(f"usage: check_wheel.py core|all, not {mode!r}")
    location = pathlib.Path(jaxlit.__file__).resolve()
    if "site-packages" not in location.parts:
        sys.exit(f"jaxlit imported from {location}, not from an installed wheel")
    failed = []
    if mode == "core":
        present = [m for m in OPTIONAL if importlib.util.find_spec(m) is not None]
        if present:
            failed.append(f"a plain install pulled in optional packages: {present}")
    names = [
        info.name
        for info in pkgutil.walk_packages(jaxlit.__path__, prefix="jaxlit.")
        if info.name not in NEVER
        and not info.name.endswith(("_test", "__main__"))
        and not (mode == "core" and _needs_extra(info.name))
    ]
    for name in sorted(names):
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 -- report every failure, not the first
            failed.append(f"{name}: {type(e).__name__}: {e}")
    print(f"{mode}: imported {len(names)} modules, {len(failed)} problems")
    if failed:
        sys.exit("\n".join(failed))


if __name__ == "__main__":
    main()
