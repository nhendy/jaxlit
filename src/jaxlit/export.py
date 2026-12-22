"""Runs on disk in the format `~/dev/mlcompare` reads.

mlcompare treats any directory holding a `config.yaml` and a `metrics.csv` as a
run, so the workdir becomes one:

    <workdir>/config.yaml    the ExperimentConfig, nested; dotted keys in the UI
    <workdir>/metrics.csv    step,train/loss,eval/model/ade,...  (sparse rows)

Point it at the parent of several workdirs to compare them:
`uv run mlcompare /tmp/jaxlit`.

The CSV is a `MetricWriter`, not a callback: train and eval scalars already
flow through the writer, so this sees every metric without a second path.
"""

import csv
import enum
import itertools
import pathlib
import types
from collections.abc import Iterator
from typing import Any, cast

import attrs
import yaml
from absl import logging

from jaxlit import distributed, tracking
from jaxlit._extras import available
from jaxlit.config import ExperimentConfig
from jaxlit.writers import (
    Figures,
    Images,
    LoggingWriter,
    MetricWriter,
    MultiWriter,
    ScalarRecord,
    Scalars,
    TensorBoardWriter,
)

CONFIG_FILE = "config.yaml"
METRICS_FILE = "metrics.csv"
STEP_COLUMN = "step"
# Names the config's tagged-union choice -- `optim.optimizer.kind: AdamW` -- so
# mlcompare can group by it. Plain field names otherwise.
KIND_KEY = "kind"


def to_plain(value: object) -> object:
    """A config tree as YAML-safe builtins. The I/O boundary: strings start here.

    attrs classes become dicts with a `kind` key naming the class; enums their
    member name; paths strings; tuples lists; functions their dotted name
    (`tasks.ppo.sharding.env_specs`), the same in every run; anything else
    unknown its repr.

    Args:
      value: a config, or any value inside one.

    Returns:
      Nested dicts, lists and scalars.
    """
    if attrs.has(cls := type(value)):
        fields = attrs.fields(cls)
        plain: dict[str, object] = {KIND_KEY: type(value).__name__}
        plain.update((f.name, to_plain(getattr(value, f.name))) for f in fields)
        return plain
    match value:
        case enum.Enum():
            return value.name
        case pathlib.Path():
            return str(value)
        case tuple() | list():
            return [to_plain(x) for x in value]
        case bool() | int() | float() | str() | None:
            return value
        case types.FunctionType() | types.BuiltinFunctionType():
            return f"{value.__module__}.{value.__qualname__}"
        case _:
            return repr(value)


def write_config(directory: pathlib.Path, config: object) -> pathlib.Path:
    """Write `config` as `<directory>/config.yaml`.

    Args:
      directory: created if missing.
      config: the config to write.

    Returns:
      The path written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CONFIG_FILE
    path.write_text(yaml.safe_dump(to_plain(config), sort_keys=False))
    return path


def _read(path: pathlib.Path) -> Iterator[ScalarRecord]:
    """The records of an existing metrics CSV.

    Args:
      path: a CSV `CsvWriter` wrote.

    Yields:
      One record per non-empty cell.
    """
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            step = int(row.pop(STEP_COLUMN))
            for name, value in row.items():
                if value:
                    yield ScalarRecord(step=step, name=name, value=float(value))


@attrs.frozen
class CsvWriter:
    """Sparse `step,<metric>...` rows, one per logged step.

    Columns appear as metrics do (eval ones only at the first eval), so the file
    is rewritten whole on `flush` rather than appended to; it is small, and the
    temp-file rename means mlcompare never reads half of one. Rows already on
    disk are loaded first, so a resumed run keeps its history; a step logged
    again overwrites the old value.
    """

    # The CSV file.
    path: pathlib.Path
    # Every scalar of the run, including rows loaded from disk.
    records: list[ScalarRecord] = attrs.field(factory=list)

    @classmethod
    def create(cls, path: pathlib.Path) -> "CsvWriter":
        """A writer of `path`, seeded with any rows already there.

        Args:
          path: the CSV file; its directory is created if missing.

        Returns:
          The writer.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        return cls(path, list(_read(path)) if path.exists() else [])

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Buffer the scalars; `flush` writes them.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        self.records.extend(
            ScalarRecord(step=step, name=n, value=v) for n, v in scalars
        )

    def write_images(self, step: int, images: Images) -> None:
        """Skipped: the CSV holds scalars only.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        return

    def write_figures(self, step: int, figures: Figures) -> None:
        """Skipped: the CSV holds scalars only.

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        return

    def flush(self) -> None:
        """Rewrite the whole CSV from the buffered records, atomically."""
        columns = sorted({r.name for r in self.records})
        index = {name: i for i, name in enumerate(columns)}
        tmp = self.path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as handle:
            out = csv.writer(handle)
            out.writerow([STEP_COLUMN, *columns])
            ordered = sorted(self.records, key=lambda r: r.step)
            for step, group in itertools.groupby(ordered, key=lambda r: r.step):
                row: list[str] = [""] * len(columns)
                for record in group:  # later writes win
                    row[index[record.name]] = f"{record.value:.7g}"
                out.writerow([str(step), *row])
        tmp.replace(self.path)


def run_writer(
    config: ExperimentConfig[Any, Any],
    workdir: pathlib.Path,
    *,
    wandb: "tracking.Wandb | None" = None,
) -> MultiWriter:
    """The run's writers, set up for the primary process.

    Log lines and an mlcompare run at `<workdir>`, plus TensorBoard under
    `<workdir>/logs` when the `tensorboard` extra is installed. Writes the
    config now, so the run shows up before step one.

    `wandb` adds a W&B run with the same config. Like the files, it comes from
    the primary process only; the others just log, so N hosts sharing a
    workdir do not race on one CSV.

    Args:
      config: the experiment; written out as `config.yaml`.
      workdir: the run's directory.
      wandb: W&B options, or None for no W&B.

    Returns:
      All writers on the primary process; log lines only elsewhere.
    """
    if not distributed.is_primary():
        return MultiWriter((LoggingWriter(),))
    write_config(workdir, config)
    writers: list[MetricWriter] = [
        LoggingWriter(),
        CsvWriter.create(workdir / METRICS_FILE),
    ]
    if available("tensorboard"):
        writers.append(TensorBoardWriter.create(workdir / "logs"))
    else:
        logging.info("tensorboard not installed; no event files (jaxlit[tensorboard])")
    if wandb is not None:
        writers.append(
            tracking.WandbWriter.create(
                wandb, workdir, cast(dict[str, Any], to_plain(config))
            )
        )
    return MultiWriter(tuple(writers))
