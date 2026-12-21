import csv
import pathlib

import pytest
import yaml

from jaxlit import export
from jaxlit.config import ExperimentConfig, LoopConfig
from jaxlit.export import CsvWriter, run_writer, to_plain
from jaxlit.optim import AdamW, Constant, OptimConfig
from jaxlit.writers import TensorBoardWriter


def test_config_yaml_names_union_choices(tmp_path: pathlib.Path) -> None:
    """config.yaml round-trips `to_plain` and names each union choice by `kind`.

    Args:
      tmp_path: the run's workdir.
    """
    cfg = ExperimentConfig(
        task=LoopConfig(num_steps=10),
        loop=LoopConfig(num_steps=10),
        optim=OptimConfig(optimizer=AdamW(lr=Constant(value=1e-3))),
        workdir=tmp_path,
    )
    run_writer(cfg).flush()
    loaded = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert loaded == to_plain(cfg)
    assert loaded["optim"]["optimizer"]["kind"] == "AdamW"
    assert loaded["optim"]["optimizer"]["lr"]["value"] == 1e-3
    assert loaded["loop"]["inner_loop"] == "SCAN"


def test_csv_is_sparse_and_survives_resume(tmp_path: pathlib.Path) -> None:
    """The CSV leaves missing values blank and keeps earlier rows across a resume.

    Args:
      tmp_path: holds the CSV.
    """
    path = tmp_path / "metrics.csv"
    writer = CsvWriter.create(path)
    writer.write_scalars(10, [("train/loss", 2.0)])
    writer.write_scalars(20, [("train/loss", 1.0)])
    writer.write_scalars(20, [("eval/acc", 0.5)])
    writer.flush()

    resumed = CsvWriter.create(path)
    resumed.write_scalars(30, [("train/loss", 0.5)])
    resumed.flush()

    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["step"] for r in rows] == ["10", "20", "30"]
    assert rows[0] == {"step": "10", "eval/acc": "", "train/loss": "2"}
    assert rows[1]["eval/acc"] == "0.5"
    assert rows[2]["train/loss"] == "0.5"


@pytest.mark.parametrize("tensorboard", [True, False])
def test_tensorboard_only_when_installed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tensorboard: bool
) -> None:
    """`run_writer` writes event files only when the tensorboard extra is present.

    Args:
      tmp_path: the run's workdir.
      monkeypatch: pretends tensorboard is missing.
      tensorboard: whether it is installed, as far as `run_writer` can tell.
    """
    monkeypatch.setattr(export, "available", lambda module: tensorboard)
    cfg = ExperimentConfig(
        task=LoopConfig(num_steps=10),
        loop=LoopConfig(num_steps=10),
        optim=OptimConfig(optimizer=AdamW(lr=Constant(value=1e-3))),
        workdir=tmp_path,
    )
    writer = run_writer(cfg)
    writer.write_scalars(1, [("train/loss", 1.0)])
    writer.flush()
    kinds = {type(w) for w in writer.writers}
    assert (TensorBoardWriter in kinds) == tensorboard
    assert (tmp_path / "logs").exists() == tensorboard
    assert (tmp_path / "metrics.csv").exists()
