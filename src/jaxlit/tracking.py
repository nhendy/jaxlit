"""Weights & Biases as one more `MetricWriter`.

Everything that logs -- `LogMetrics`, `Evaluate`, a task's own callbacks such
as `tasks.flow.sampler.SampleGrid` -- already talks to a `MetricWriter`, so W&B
needs no callback of its own: `run_writer(cfg, wandb=Wandb(project=...))` adds
this writer next to TensorBoard and the mlcompare CSV, and every scalar and
image reaches all three.

    python -m examples.mnist.main --workdir=... --wandb_project=jaxlit
    python -m examples.mnist.main --workdir=... --wandb_project=jaxlit --wandb_mode=offline

Needs the `wandb` extra (`pip install jaxlit[wandb]`) only to log; the options
here import without it. The `--wandb_*` flags live in `jaxlit.cli`.
"""

import enum
import pathlib
from typing import Any

import attrs
import numpy as np

from jaxlit._extras import require
from jaxlit.writers import Figures, Images, Scalars, to_uint8

# The id of the W&B run that logs this workdir. Kept beside the checkpoints so
# a resumed job appends to the same run instead of starting a new one.
RUN_ID_FILE = "wandb_run_id"


class Mode(enum.Enum):
    """How the W&B run logs."""

    ONLINE = "online"
    # Logs to <workdir>/wandb; upload later with `wandb sync`.
    OFFLINE = "offline"
    # Every call is a no-op. For tests and dry runs.
    DISABLED = "disabled"


@attrs.frozen(kw_only=True)
class Wandb:
    """Which W&B run to log to, and how."""

    # W&B project.
    project: str
    # W&B team or user; None for the default.
    entity: str | None = None
    # Defaults to the workdir's name.
    name: str | None = None
    # Groups runs, e.g. a sweep.
    group: str | None = None
    # Run tags.
    tags: tuple[str, ...] = ()
    # Online, offline or disabled.
    mode: Mode = Mode.ONLINE


@attrs.frozen
class WandbWriter:
    """A `MetricWriter` over one W&B run.

    The run is a handle to an external service, held the same way
    `TensorBoardWriter` holds its event file: this object never changes, the
    service's state does.
    """

    # The `wandb.init` run handle.
    run: Any

    @classmethod
    def create(
        cls, options: Wandb, workdir: pathlib.Path, config: dict[str, Any]
    ) -> "WandbWriter":
        """Start or resume the W&B run of `workdir`.

        The run id is kept in `<workdir>/wandb_run_id`, so a resumed job appends
        to the same run.

        Args:
          options: project, naming and mode of the run.
          workdir: the run's workdir; W&B files and the run id go here.
          config: the experiment config as plain builtins, shown in W&B.

        Returns:
          A writer over the run.
        """
        workdir.mkdir(parents=True, exist_ok=True)
        id_file = workdir / RUN_ID_FILE
        run_id = id_file.read_text().strip() if id_file.exists() else None
        wandb = require("wandb", extra="wandb")
        run = wandb.init(
            project=options.project,
            entity=options.entity,
            name=options.name or workdir.name,
            group=options.group,
            tags=list(options.tags),
            config=config,
            dir=str(workdir),
            mode=options.mode.value,
            id=run_id,
            resume="allow",
        )
        if options.mode is not Mode.DISABLED:
            id_file.write_text(run.id)
        return cls(run)

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Log the scalars at `step`.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        self.run.log(dict(scalars), step=step)

    def write_images(self, step: int, images: Images) -> None:
        """Log the images at `step`.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        wandb = require("wandb", extra="wandb")
        self.run.log(
            {name: wandb.Image(_for_wandb(image)) for name, image in images},
            step=step,
        )

    def write_figures(self, step: int, figures: Figures) -> None:
        """Log the figures at `step`, interactive (`wandb.Plotly`).

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        # wandb.Plotly keeps the figure interactive: zoom, pan and hover in
        # the W&B panel, not a screenshot.
        wandb = require("wandb", extra="wandb")
        self.run.log(
            {name: wandb.Plotly(figure) for name, figure in figures}, step=step
        )

    def flush(self) -> None:
        """Nothing to do: W&B streams in the background."""
        # W&B streams in the background; `finish` runs at interpreter exit.
        return


def _for_wandb(image: np.ndarray) -> np.ndarray:
    """An image in the form `wandb.Image` takes.

    Args:
      image: `(h, w, c)`, c in {1, 3}, float in [0, 1] or uint8.

    Returns:
      uint8 pixels, `(h, w)` if single-channel.
    """
    pixels = to_uint8(image)
    return pixels[..., 0] if pixels.shape[-1] == 1 else pixels
