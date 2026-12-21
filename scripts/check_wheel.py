"""Import every module of an installed jaxlit, as a user would get it.

CI runs this against the built wheel in a fresh venv, outside the repo, so a
module that imports something the wheel does not ship or declare fails here
instead of on a user's machine.

    uv build
    uv venv /tmp/wheel && uv pip install --python /tmp/wheel dist/*.whl
    /tmp/wheel/bin/python -I scripts/check_wheel.py
"""

import importlib
import pathlib
import pkgutil
import sys

import jaxlit

# Modules that need something a plain install does not have, and why.
SKIP = {
    # Builds pytest fixtures: needs the `testing` extra.
    "jaxlit.testing.fixtures",
    # Imports WOMD protobuf stubs, which are generated locally, not shipped.
    "jaxlit.av.sources.womd",
}


def main() -> None:
    """Import each module; exit non-zero if any fails or the repo is on the path."""
    location = pathlib.Path(jaxlit.__file__).resolve()
    if "site-packages" not in location.parts:
        sys.exit(f"jaxlit imported from {location}, not from an installed wheel")
    failed = []
    names = [
        info.name
        for info in pkgutil.walk_packages(jaxlit.__path__, prefix="jaxlit.")
        if info.name not in SKIP and not info.name.endswith(("_test", "__main__"))
    ]
    for name in sorted(names):
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 -- report every failure, not the first
            failed.append(f"{name}: {type(e).__name__}: {e}")
    print(f"imported {len(names) - len(failed)} of {len(names)} modules")
    if failed:
        sys.exit("\n".join(failed))


if __name__ == "__main__":
    main()
