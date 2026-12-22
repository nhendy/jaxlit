"""Shape checks: write the shape of one example; batch dims are implied.

`jl.common.shapes.data` on a batch class, `jl.common.shapes.check` on a function. See
docs/shape_checks.md.
"""

from jaxlit.common.shapes.batched import check, data, lift

__all__ = ["check", "data", "lift"]
