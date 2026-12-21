# jaxlit

[![CI](https://github.com/nhendy/jaxlit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nhendy/jaxlit/actions/workflows/ci.yml?query=branch%3Amain)

A PyTorch Lightning-style training framework for JAX: a training loop,
callbacks, and the models and data pipelines built on them.

## Install

```sh
uv add "jaxlit @ git+https://github.com/nhendy/jaxlit"
# with extras: tensorboard, wandb, grain, av, viz, testing, gpu, or all
uv add "jaxlit[tensorboard,wandb] @ git+https://github.com/nhendy/jaxlit"
```

The plain install logs to stdout and CSV. An extra adds what its name says;
using a feature whose extra is missing raises an `ImportError` naming it.

The package lives in `src/jaxlit/`; `examples/mnist` shows a complete task.

## Checks

CI runs on every pull request and every push to `main`:

```sh
uv run ruff check . && uv run ruff format --check .
uv run ty check --error-on-warning
JAX_PLATFORMS=cpu uv run pytest --cov
```

The last line fails if line and branch coverage drops below the `fail_under`
value in `pyproject.toml`. Each CI run's summary page shows a per-file
coverage table.
