# jaxlit

[![CI](https://github.com/nhendy/jaxlit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nhendy/jaxlit/actions/workflows/ci.yml?query=branch%3Amain)

A small, typed training framework for JAX, in the spirit of PyTorch Lightning.
You write a task (what to learn) and a data class (where batches come from).
jaxlit handles the loop, compilation, sharding across devices and hosts,
checkpoints, evaluation and logging.

## Quickstart

```sh
# 1. Install uv (skip if you have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create a project
uvx --from git+https://github.com/nhendy/jaxlit jaxlit new my-project
cd my-project

# 3. Train
uv run python -m my_project --preset=tiny --workdir=runs/first
```

The loss falls within a minute on a laptop CPU, on synthetic data, with no
download. Metrics are in `runs/first/metrics.csv` and the full config in
`runs/first/config.yaml`. `uv run pytest` runs the project's tests.

## Make it your own

A project is two small pieces, joined by a config.

**The task** (`src/my_project/task.py`) is what to learn: the model, the loss,
the metrics and the optimizer. It never sees where batches come from.

```python
@attrs.frozen(kw_only=True)
class MyTask(jl.SupervisedTask[Batch, jax.Array, jax.Array, Metrics]):
    # Settings: plain fields, recorded in config.yaml
    hidden: tuple[int, ...] = (256, 256)
    optim: jl.OptimConfig = jl.OptimConfig(
        optimizer=jl.AdamW(lr=jl.Constant(value=1e-3))
    )

    @property
    def model(self):
        mlp = jl.common.nn.MLPConfig(
            hidden=self.hidden, norm="layer", activation="relu"
        )
        return jl.LinenModel(module=mlp.make(OUT_DIM))

    # Traced inside jit
    def inputs(self, batch):
        return batch.x

    def loss(self, out, batch):  # per example; the step minimizes the mean
        return jnp.mean((out - batch.y) ** 2, axis=-1)

    def metrics(self, out, batch, mask):
        return Metrics(
            loss=clu.Average.from_model_output(self.loss(out, batch), mask=mask)
        )
```

**The data** (`src/my_project/data.py`) is where batches come from. Any class
with `train` and `eval` methods works; there is no base class. They run once
per run, on the host.

```python
@attrs.frozen(kw_only=True)
class MyData:
    batch_size: int = 128  # over all GPUs and hosts

    def train(self, *, seed, shard, start):  # any iterable of batches
        size = shard.local_size(self.batch_size)  # this process's part
        ds = grain.MapDataset.source(my_examples("train")).shuffle(seed=seed).repeat()
        return ds[shard.index :: shard.count].batch(size)[start:].to_iter_dataset()

    def eval(self, *, shard):  # named eval sets, logged as eval/<name>/...
        ds = grain.MapDataset.source(my_examples("val"))[shard.index :: shard.count]
        return {"val": ds.batch(shard.local_size(1000)).to_iter_dataset()}
```

`start` is the number of batches already trained on: 0, or more when a run
resumes.

**Presets** (`presets.py`) join them. Each is an `ExperimentConfig` of a task,
its data and how long to train, listed in an enum whose values are the
configs. The same task can train on other data by pointing a preset at it.

```python
@enum.unique
class Preset(enum.Enum):
    _value_: jl.ExperimentConfig[MyTask, MyData]

    DEFAULT = jl.ExperimentConfig(
        task=MyTask(), data=MyData(), loop=jl.LoopConfig(num_steps=5_000)
    )
    TINY = jl.ExperimentConfig(
        task=MyTask(hidden=(64,)),
        data=MyData(batch_size=32),
        loop=jl.LoopConfig(num_steps=500),
    )
```

`__main__.py` is one line, `jl.cli.main(Preset)`. The command line picks a
preset and nothing else: to try wider layers, add a preset.

```python
    WIDE = attrs.evolve(DEFAULT, task=MyTask(hidden=(512, 512)))
```

```sh
uv run python -m my_project --preset=wide --workdir=runs/wide
```

Every run is then one that code names, and its preset says exactly what ran.

## Recipes

| I want to | Do this |
|---|---|
| Train on GPU | `uv sync --extra gpu` |
| Log to Weights & Biases | `uv sync --extra wandb`, then add `--wandb_project=my-project` |
| Resume a run | Run the same command with the same `--workdir` |
| Use several GPUs on one machine | Nothing: one process uses them all |
| Use several hosts, or RunPod | See [Several GPUs and machines](#several-gpus-and-machines) |
| Save more often | `triggers=jl.Triggers(checkpoint=jl.Every(n=200, and_at_end=True))` |
| Shard weights (FSDP, tensor parallel) | `parallelism=jl.parallelism.tensor_parallel(model=4)` in a preset |
| Shard an unusual state (RL envs) | `parallelism=jl.ParallelismConfig(sharding=jl.Custom(specs=...))` |
| Guard or check every step | A `jl.StepHook` in a preset's `hooks=` |
| Run something every N steps | Write a `jl.Callback`; pass `callbacks=` to `jl.cli.main` or `jl.run` |
| Take full control of the step (RL, an EMA of the weights, GANs) | Subclass `jl.Task` instead of `jl.SupervisedTask` |
| Check array shapes | Decorate batches with `@jl.common.shapes.data(...)`; run with `--shape_checks` |
| Test my task | `jl.testing.assert_overfits(MyTask(), batch, steps=100, metric="loss", at_most=0.05)` |
| Train on real data | Write another data class; point a preset's `data=` at it |

## Several GPUs and machines

One process uses every GPU of its machine, so a RunPod pod with 4 GPUs runs the
quickstart command unchanged. `batch_size` is the global batch: a preset trains
on the same batches on 1 GPU or on 16.

Across machines, run one process on each and tell it how to find the others:

```sh
python -m my_project --workdir=/shared/runs/a \
    --coordinator=<host 0>:1234 --num_processes=2 --process_id=<0 or 1>
```

Those three flags are all jaxlit asks of a launcher. `examples/launch` has two
to copy: `runpod.sh`, for a pod or an Instant Cluster, and `local.py`, for
several processes on one machine. A program that calls
`jax.distributed.initialize` itself, as Ray does, can call `jl.run` directly.
The workdir must be on a disk that every machine mounts.

**When something fails**, run the same command again; both example launchers do.

- The state is saved every 1,000 steps (`Triggers.checkpoint`), and whenever the
  run ends early: a SIGTERM, a callback's `STOP`, or data that runs out.
- The rerun continues with the first batch that the checkpoint had not used, so it
  trains on the same batches as a run that never stopped. That holds on a
  different number of machines too.
- If one process dies, the others exit too, within about two minutes.
- After a SIGTERM the exit code is 143, so a launcher can tell it from a finished
  run.

Not saved: a callback's own state, such as `EarlyStop`'s best value so far.

`examples/mnist` is a complete task (`MnistTask`) and data (`MnistData`) on real data.

## Install into an existing project

```sh
uv add "jaxlit @ git+https://github.com/nhendy/jaxlit@v0.4.0"
# extras: tensorboard, wandb, grain, av, viz, testing, gpu, or all
uv add "jaxlit[tensorboard,wandb] @ git+https://github.com/nhendy/jaxlit@v0.4.0"
```

The plain install logs to stdout and CSV. An extra adds what its name says;
using a feature whose extra is missing raises an `ImportError` naming it.
Then copy `data.py`, `presets.py` and `__main__.py` from a fresh `jaxlit new`
project.

## How it works

- **Task**: a frozen class. Its fields are the settings, and its step methods
  are pure and get jitted.
- **Data**: a frozen class with `train` and `eval`, run once on the host.
- **`ExperimentConfig`**: task + data + loop + triggers + parallelism + hooks,
  each answering one question. It's the only place the task and the data meet;
  the type checker rejects data whose batches don't match the task's. A
  setting goes with the part whose results depend on it: parallelism changes
  only speed and memory, so it is the experiment's, not the task's; an average of
  the weights the task evaluates is the task's own step, not a hook.
- **`jl.run`**: builds writers, the device mesh and checkpoints, restores or
  initializes the state (a checkpoint resumes under any parallelism), adds the callbacks `ExperimentConfig.triggers` ask
  for, then calls `jl.fit`.
- **`jl.fit`**: the loop. It runs `steps_per_call` compiled steps at a time
  and calls callbacks in between.
- **`jl.common`**: utilities with no framework in them: model building blocks
  (`common.nn`), shape checks (`common.shapes`) and 2D geometry. Usable
  without the training loop.
- **Callbacks and hooks**: callbacks do side effects between compiled calls,
  and need what `run` built (`jl.RunContext`), so they are code; hooks are pure,
  compiled into the step, and part of the config. A hook must be optional:
  the task still runs correctly without it.

## Working on jaxlit itself

The package lives in `src/jaxlit/`, tests beside the code; `CLAUDE.md`
describes the layout and conventions. CI runs on every pull request and every
push to `main`:

```sh
uv sync --extra all
uv run ruff check . && uv run ruff format --check .
uv run ty check --error-on-warning
JAX_PLATFORMS=cpu uv run pytest --cov
```

The last line fails if line and branch coverage drops below the `fail_under`
value in `pyproject.toml`. Each CI run's summary page shows a per-file
coverage table.

### Releasing

Bump the version (`uv version --bump minor`), merge, then push a tag that
matches it (`git tag v0.3.0 && git push origin v0.3.0`). The release workflow
builds the wheel, checks that it imports, and attaches it to a GitHub release.
`jaxlit new` pins new projects to the release it came from.

## License

[0BSD](LICENSE): use, change, sell or redistribute the code for any purpose,
with no attribution required.

The exception is the sample scenarios in `src/jaxlit/av/testdata/argoverse/`,
which only the tests use. They belong to Argoverse and are
[CC BY-NC-SA 4.0](src/jaxlit/av/testdata/argoverse/LICENSE.md), non-commercial
use only. `pip install` from a wheel or from git does not install them. The
datasets that `jaxlit.av` reads have their own licenses too.
