# jaxlit

[![CI](https://github.com/nhendy/jaxlit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nhendy/jaxlit/actions/workflows/ci.yml?query=branch%3Amain)

A PyTorch Lightning-style training framework for JAX: a training loop,
callbacks, and the models and data pipelines built on them.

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
