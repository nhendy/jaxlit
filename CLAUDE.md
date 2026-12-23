# jaxlit

## Layout

jaxlit is an installable package in `src/jaxlit/`; tests sit beside the code
and are left out of the wheel.

| Path | What |
|---|---|
| `src/jaxlit/` | the training framework: `Task`, `Data`, `fit`, `run`, callbacks, hooks, sharding, `parallelism` |
| `src/jaxlit/common/` | utilities with no framework in them (below) |
| `src/jaxlit/common/shapes/` | shape checks (`batched`, `checks`) and array helpers |
| `src/jaxlit/common/nn/` | model building blocks: MLP, embeddings, transformer |
| `src/jaxlit/common/geometry.py`, `converters.py` | 2D geometry; attrs converters |
| `src/jaxlit/av/` | AV datasets (AV2, WOMD, nuScenes): schema, ingest, pipelines |
| `src/jaxlit/testing/` | toy tasks and multi-device helpers, public for users' tests |
| `src/jaxlit/templates/project/` | the project `jaxlit new` writes (`*.tmpl`) |
| `examples/` | tasks built on jaxlit; not in the wheel |
| `examples/launch/` | launchers to copy: local processes, RunPod |

A module that a plain `pip install jaxlit` cannot import breaks users: CI builds
the wheel and imports every module from it, once without extras and once with
all of them (`scripts/check_wheel.py`).

- **Heavy dependencies are extras** (`tensorboard`, `wandb`, `grain`, `av`, `viz`,
  `testing`; see `pyproject.toml`). Outside `jaxlit.av`, import one with
  `jaxlit._extras.require(...)` inside the function that needs it, never at
  module top.
- **`jaxlit.common` never imports the framework**; the framework and `jaxlit.av`
  may import `common`. `common/boundary_test.py` enforces it. A general
  utility goes in `common`; anything that knows about tasks, states or the
  loop does not.
- **Flags live only in `jaxlit/cli.py`.** A library module never calls
  `flags.DEFINE_*`: importing jaxlit must not add flags to a user's program.

- **Launching stays outside.** The library knows `jaxlit.distributed.initialize`
  and the flags for it, never a provider or a scheduler. Launchers are examples.
- **Batch sizes are global.** Divide with `Shard.local_size`, and slice the
  shuffled stream by `shard`, so batches do not depend on the process count.
- **Data must honor `start`.** A resumed run has to see the batches it has left.
- **The quickstart is tested.** `scaffold_test.py` generates a project with
  `jaxlit new`, lints it, runs its tests and trains it. Change the templates and
  the README's quickstart together.

## Shape specs

Every function and data class that takes or returns arrays declares its shapes.
**Before writing or changing a spec, read [docs/shape_checks.md](docs/shape_checks.md)**:
how eincheck works, what `jaxlit.common.shapes.batched` adds, and what neither checks.

The rules that get broken most:

1. **Use `jaxlit.common.shapes.batched`**, and write the shape of one example. Batch dims are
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
`examples/` and `jaxlit.av` still use single letters; rename them when you touch them.

## Checks

CI (`.github/workflows/ci.yml`) runs these; run them before pushing:

```sh
uv run ruff check . && uv run ruff format --check .
uv run ty check --error-on-warning
JAX_PLATFORMS=cpu uv run pytest --cov   # fails below fail_under in pyproject.toml
```

Suppress a ty diagnostic with `# ty: ignore[rule]` on the line, and say why;
`# pyright: ignore` does nothing.
