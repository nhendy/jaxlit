# jaxlit

## Shape specs

Every function and data class that takes or returns arrays declares its shapes.
**Before writing or changing a spec, read [docs/shape_checks.md](docs/shape_checks.md)**:
how eincheck works, what `commmon.batched` adds, and what neither checks.

The rules that get broken most:

1. **Use `commmon.batched`**, and write the shape of one example. Batch dims are
   implied.
2. **A dim name checks something only if it appears twice.** Find every output dim
   among the inputs.
3. **`...` checks nothing.** Use it for `self`, configs, and arguments whose shape
   cannot be written; say in a comment what checks those instead.
4. **`n_queries $` works in `batched` only.** Raw eincheck accepts `$` alone.
5. **Names are words**: `n_queries n_heads head_dim`, never `t h c`.
6. **Test that a wrong shape is rejected.** Passing on right shapes proves nothing.

### Vocabulary

Use these names. A file that needs others lists them in its module docstring.

| Name | Meaning |
|---|---|
| `batch` | reserved for the implied batch dims; write it only in docstrings and raw eincheck |
| `n_queries`, `n_keys` | tokens that look, tokens looked at |
| `n_neighbors` | keys one query keeps |
| `n_heads`, `head_dim` | attention heads, channels of one head |
| `d_model` | features of one token |
| `n_points` | points of one polyline |

Counts start with `n_`. Sizes of a feature axis end in `_dim`, except `d_model`.
`tasks/` and `data/` still use single letters; rename them when you touch them.

## Checks

CI (`.github/workflows/ci.yml`) runs these; run them before pushing:

```sh
uv run ruff check . && uv run ruff format --check .
uv run ty check --error-on-warning
JAX_PLATFORMS=cpu uv run pytest --cov   # fails below fail_under in pyproject.toml
```

Suppress a ty diagnostic with `# ty: ignore[rule]` on the line, and say why;
`# pyright: ignore` does nothing.
