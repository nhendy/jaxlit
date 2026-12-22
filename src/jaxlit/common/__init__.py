"""Utilities with no framework in them: geometry, model building blocks, shape checks.

Nothing here imports the rest of jaxlit (a test checks it), so any of it can
be used without the training loop.

| Module | What |
|---|---|
| `jaxlit.common.geometry` | 2D geometry primitives, numpy or jax |
| `jaxlit.common.converters` | attrs converters for config fields |
| `jaxlit.common.nn` | MLP, embeddings, transformer |
| `jaxlit.common.shapes` | shape checks (`batched`, `checks`) and array helpers |
| `jaxlit.common.trees` | pure pytree functions (`moving_average`) |
"""

from jaxlit.common import converters, geometry, nn, shapes, trees

__all__ = ["converters", "geometry", "nn", "shapes", "trees"]
