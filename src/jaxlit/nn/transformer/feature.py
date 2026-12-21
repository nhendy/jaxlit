"""Logical names of weight dims, for sharding rules to place on a mesh."""

import enum


class Feature(enum.Enum):
    """What a weight dim means. `jaxlit.distributed.Rule`s place these on the mesh."""

    # The residual stream: every block reads and writes this width.
    EMBED = "embed"
    # Inside a block, between its two matmuls.
    HIDDEN = "hidden"
