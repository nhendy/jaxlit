"""Metric writers. Values are `(name, value)` pairs, never dicts.

Why not `clu.metric_writers`: importing anything under it runs the package
`__init__`, which imports TensorFlow, and TensorFlow and Grain segfault when
loaded into the same process. The TensorBoard writer here uses the
`tensorboard` package's own event-file writer and protos, which need no TF.
"""

import io
import pathlib
import time
from collections.abc import Iterable
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

import attrs
import numpy as np
from absl import logging
from PIL import Image

from jaxlit._extras import require

if TYPE_CHECKING:
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

type Scalars = Iterable[tuple[str, float]]
# `(name, image)` with image `(h, w, c)`, c in {1, 3}, float in [0, 1] or uint8.
type Images = Iterable[tuple[str, np.ndarray]]


class Figure(Protocol):
    """An interactive figure -- in practice a `plotly.graph_objects.Figure`.

    Structural, so `core` does not import plotly: anything that serializes to
    plotly JSON qualifies.
    """

    def to_json(self, *args: Any, **kwargs: Any) -> Any:
        """Serialize the figure to plotly JSON.

        Args:
          *args: forwarded to the figure's serializer.
          **kwargs: forwarded to the figure's serializer.

        Returns:
          The JSON string.
        """
        ...


type Figures = Iterable[tuple[str, Figure]]


class MetricWriter(Protocol):
    """Where logged values go: log lines, TensorBoard, CSV, W&B, memory."""

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Write scalar values.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        ...

    def write_images(self, step: int, images: Images) -> None:
        """Write images.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        ...

    def write_figures(self, step: int, figures: Figures) -> None:
        """Interactive figures. Writers that cannot show one skip it.

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        ...

    def flush(self) -> None:
        """Make everything written so far visible to readers."""
        ...


@attrs.frozen
class LoggingWriter:
    """Writes values as absl log lines; images and figures by name only."""

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Log all scalars on one line, `[step] name=value, ...`.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        line = ", ".join(f"{name}={value:.6g}" for name, value in scalars)
        logging.info("[%d] %s", step, line)

    def write_images(self, step: int, images: Images) -> None:
        """Log each image's name and shape.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        for name, image in images:
            logging.info("[%d] image %s %s", step, name, image.shape)

    def write_figures(self, step: int, figures: Figures) -> None:
        """Log each figure's name.

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        for name, _ in figures:
            logging.info("[%d] figure %s", step, name)

    def flush(self) -> None:
        """Nothing to flush."""
        return


@attrs.frozen(kw_only=True)
class ScalarRecord:
    """One scalar as `InMemoryWriter` and `CsvWriter` keep it."""

    # Training step.
    step: int
    # Metric name.
    name: str
    # Its value.
    value: float


@attrs.frozen(kw_only=True)
class ImageRecord:
    """One image as `InMemoryWriter` keeps it."""

    # Training step.
    step: int
    # Image name.
    name: str
    # `(h, w, c)` pixels.
    image: np.ndarray = attrs.field(eq=False)


@attrs.frozen(kw_only=True)
class FigureRecord:
    """One figure as `InMemoryWriter` keeps it."""

    # Training step.
    step: int
    # Figure name.
    name: str
    # The figure.
    figure: Figure = attrs.field(eq=False)


@attrs.frozen
class InMemoryWriter:
    """Records everything it is given. For tests.

    Frozen like every other static object; the record lists are the one piece
    of mutable state, owned here so nothing else holds it.
    """

    # Every scalar written, in order.
    scalars: list[ScalarRecord] = attrs.field(factory=list)
    # Every image written, in order.
    images: list[ImageRecord] = attrs.field(factory=list)
    # Every figure written, in order.
    figures: list[FigureRecord] = attrs.field(factory=list)

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Append the scalars to `scalars`.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        self.scalars.extend(
            ScalarRecord(step=step, name=n, value=v) for n, v in scalars
        )

    def write_images(self, step: int, images: Images) -> None:
        """Append the images to `images`.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        self.images.extend(ImageRecord(step=step, name=n, image=i) for n, i in images)

    def write_figures(self, step: int, figures: Figures) -> None:
        """Append the figures to `figures`.

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        self.figures.extend(
            FigureRecord(step=step, name=n, figure=f) for n, f in figures
        )

    def flush(self) -> None:
        """Nothing to flush."""
        return


def to_uint8(image: np.ndarray) -> np.ndarray:
    """An image as uint8 pixels.

    Args:
      image: uint8, or float in [0, 1] (clipped to it).

    Returns:
      `image` unchanged if already uint8, else rounded to 0..255.
    """
    if image.dtype == np.uint8:
        return image
    return (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _png(image: np.ndarray) -> bytes:
    """Encode an image as PNG.

    Args:
      image: `(h, w, c)`, c in {1, 3}, float in [0, 1] or uint8.

    Returns:
      The PNG bytes; single-channel images become grayscale.
    """
    pixels = to_uint8(image)
    if pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def _protos() -> tuple[ModuleType, ModuleType]:
    """TensorBoard's event and summary protos; needs the `tensorboard` extra.

    Returns:
      `(event_pb2, summary_pb2)`.
    """
    return (
        require("tensorboard.compat.proto.event_pb2", extra="tensorboard"),
        require("tensorboard.compat.proto.summary_pb2", extra="tensorboard"),
    )


@attrs.frozen
class TensorBoardWriter:
    """Event files TensorBoard reads, written without TensorFlow.

    Needs the `tensorboard` extra: `pip install jaxlit[tensorboard]`.
    """

    # The event file.
    writer: "EventFileWriter"

    @classmethod
    def create(cls, logdir: pathlib.Path) -> "TensorBoardWriter":
        """A writer of a new event file under `logdir`.

        Args:
          logdir: directory TensorBoard is pointed at; created if missing.

        Returns:
          The writer.
        """
        events = require(
            "tensorboard.summary.writer.event_file_writer", extra="tensorboard"
        )
        logdir.mkdir(parents=True, exist_ok=True)
        return cls(events.EventFileWriter(str(logdir)))

    def _write(self, step: int, values: list[Any]) -> None:
        """Write one event holding `values` at `step`.

        Args:
          step: the training step.
          values: summary values to put in the event.
        """
        event_pb2, summary_pb2 = _protos()
        summary = summary_pb2.Summary(value=values)
        self.writer.add_event(
            event_pb2.Event(wall_time=time.time(), step=step, summary=summary)
        )

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Write the scalars as one event.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        _, summary_pb2 = _protos()
        self._write(
            step,
            [summary_pb2.Summary.Value(tag=n, simple_value=v) for n, v in scalars],
        )

    def write_images(self, step: int, images: Images) -> None:
        """Write the images, PNG-encoded, as one event.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        _, summary_pb2 = _protos()
        values = []
        for name, image in images:
            h, w, c = image.shape
            encoded = summary_pb2.Summary.Image(
                height=h, width=w, colorspace=c, encoded_image_string=_png(image)
            )
            values.append(summary_pb2.Summary.Value(tag=name, image=encoded))
        self._write(step, values)

    def write_figures(self, step: int, figures: Figures) -> None:
        """Skipped: TensorBoard has no interactive figure panel.

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        # TensorBoard has no interactive figure panel, and rasterizing plotly
        # needs kaleido and a headless Chrome. Images are the TensorBoard route.
        return

    def flush(self) -> None:
        """Flush the event file."""
        self.writer.flush()


@attrs.frozen
class MultiWriter:
    """Fans every write out to several writers, in order."""

    # Written to in order.
    writers: tuple[MetricWriter, ...]

    def write_scalars(self, step: int, scalars: Scalars) -> None:
        """Write the scalars to every writer.

        Args:
          step: the training step the values belong to.
          scalars: `(name, value)` pairs.
        """
        scalars = tuple(scalars)
        for writer in self.writers:
            writer.write_scalars(step, scalars)

    def write_images(self, step: int, images: Images) -> None:
        """Write the images to every writer.

        Args:
          step: the training step the images belong to.
          images: `(name, image)` pairs; image `(h, w, c)`, c in {1, 3}, float in
            [0, 1] or uint8.
        """
        images = tuple(images)
        for writer in self.writers:
            writer.write_images(step, images)

    def write_figures(self, step: int, figures: Figures) -> None:
        """Write the figures to every writer.

        Args:
          step: the training step the figures belong to.
          figures: `(name, figure)` pairs.
        """
        figures = tuple(figures)
        for writer in self.writers:
            writer.write_figures(step, figures)

    def flush(self) -> None:
        """Flush every writer."""
        for writer in self.writers:
            writer.flush()


def default_writer(logdir: pathlib.Path) -> MultiWriter:
    """Log lines plus TensorBoard event files under `logdir`.

    Args:
      logdir: TensorBoard log directory; created if missing.

    Returns:
      The combined writer.
    """
    return MultiWriter((LoggingWriter(), TensorBoardWriter.create(logdir)))
