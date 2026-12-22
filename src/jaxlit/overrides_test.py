"""`--set` overrides: each settable type, and every way an override is refused."""

import enum
import pathlib

import attrs
import pytest

from jaxlit.callbacks import AtEnd, Every, Trigger
from jaxlit.common.nn.mlp import MLPConfig
from jaxlit.config import ExperimentConfig, InnerLoop, LoopConfig, Triggers
from jaxlit.optim import AdamW, Constant, OptimConfig
from jaxlit.overrides import apply


class Color(enum.Enum):
    """An enum field."""

    RED = enum.auto()
    BLUE = enum.auto()


@attrs.frozen(kw_only=True)
class Settings:
    """One field of every settable kind."""

    count: int = 1
    rate: float = 0.5
    name: str = "a"
    on: bool = False
    path: pathlib.Path = pathlib.Path("x")
    color: Color = Color.RED
    sizes: tuple[int, ...] = (1, 2)
    pair: tuple[int, float] = (1, 2.0)
    maybe: int | None = None
    trigger: Trigger | None = AtEnd()
    optim: OptimConfig = OptimConfig(optimizer=AdamW(lr=Constant(value=1e-3)))


def experiment() -> ExperimentConfig[Settings, Settings]:
    """A config around `Settings`.

    Returns:
      The config.
    """
    return ExperimentConfig(
        task=Settings(), data=Settings(), loop=LoopConfig(num_steps=10)
    )


def test_every_settable_type() -> None:
    """Each value is parsed by its field's annotated type."""
    got = apply(
        experiment(),
        [
            "task.count=7",
            "task.rate=1e-4",
            "task.name=bee",
            "task.on=TRUE",
            "task.path=/tmp/runs",
            "task.color=blue",
            "task.sizes=512, 256",
            "task.pair=3,0.25",
            "task.maybe=4",
            "loop.inner_loop=unroll",
            "loop.mesh.fsdp=2",
        ],
    ).task
    assert got.count == 7 and got.rate == 1e-4 and got.name == "bee" and got.on
    assert got.path == pathlib.Path("/tmp/runs")
    assert got.color is Color.BLUE
    assert got.sizes == (512, 256) and got.pair == (3, 0.25)
    assert got.maybe == 4


def test_none_empty_tuple_and_nested_fields() -> None:
    """None where allowed, `()` from nothing, and fields inside a union choice."""
    got = apply(
        experiment(),
        [
            "task.trigger=none",
            "task.sizes=",
            "task.optim.optimizer.lr.value=3e-4",
            "triggers.eval=None",
        ],
    )
    assert got.task.trigger is None
    assert got.task.sizes == ()
    assert got.task.optim.optimizer == AdamW(lr=Constant(value=3e-4))
    assert got.triggers.eval is None


def test_later_assignment_wins_and_the_original_is_untouched() -> None:
    """Assignments apply in order; the input config never changes."""
    original = experiment()
    got = apply(original, ["loop.num_steps=20", "loop.num_steps=30"])
    assert got.loop.num_steps == 30
    assert original.loop.num_steps == 10


def test_works_on_any_task_type() -> None:
    """A field of the generic `task` is typed by the task's own class."""
    cfg = ExperimentConfig(
        task=MLPConfig(hidden=(8,), norm="layer", activation="relu"),
        data=Settings(),
        loop=LoopConfig(num_steps=10),
    )
    got = apply(cfg, ["task.hidden=4,4", "data.count=3"])
    assert got.task.hidden == (4, 4)
    # The data is typed by its own class too, and set independently of the task.
    assert got.data.count == 3


@pytest.mark.parametrize(
    "assignment, message",
    [
        ("loop.num_steps", "expected path=value"),
        ("=3", "expected path=value"),
        ("loop.nm_steps=3", "no field 'nm_steps'"),
        ("loop.num_steps.x=3", "has no fields"),
        ("loop.num_steps=ten", "expected int"),
        ("task.on=maybe", "expected true or false"),
        ("task.color=green", "one of RED, BLUE"),
        ("task.pair=1", "expected 2 values"),
        ("task.count=none", "expected int"),
        ("task.trigger=every", "a choice between Every, AtEnd"),
        ("task.optim.optimizer=Sgd", "a choice between"),
        ("loop.mesh=2", "a nested config"),
        # Validators run again: num_steps=10 is no multiple of 4.
        ("loop.steps_per_call=4", "not a multiple"),
    ],
)
def test_refused(assignment: str, message: str) -> None:
    """Bad paths, unparseable values, union choices and invalid configs fail.

    Args:
      assignment: the `--set` value.
      message: part of the expected error.
    """
    with pytest.raises(ValueError, match=message):
        apply(experiment(), [assignment])


def test_triggers_default() -> None:
    """The default triggers log, evaluate at the end too, and checkpoint at the end."""
    assert Triggers() == Triggers(
        log=Every(n=100), eval=Every(n=1000, and_at_end=True), checkpoint=AtEnd()
    )
    assert InnerLoop.SCAN.name == "SCAN"
