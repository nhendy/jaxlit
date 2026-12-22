"""Named MNIST experiments: pick one with `--preset`.

Each member's value is its whole config; a different run is another member.
"""

import enum

import attrs

from examples.mnist.data import MnistData
from examples.mnist.task import MnistTask
from jaxlit.callbacks import Every
from jaxlit.config import ExperimentConfig, LoopConfig, Triggers
from jaxlit.optim import AdamW, OptimConfig, WarmupCosine

_STEPS = 3000

_DEFAULT = ExperimentConfig(
    # AdamW with peak lr 2e-3, linear warmup over 200 steps, then cosine decay
    # to 0.
    task=MnistTask(
        optim=OptimConfig(
            optimizer=AdamW(
                lr=WarmupCosine(peak=2e-3, warmup_steps=200, decay_steps=_STEPS)
            )
        )
    ),
    data=MnistData(),
    loop=LoopConfig(num_steps=_STEPS, steps_per_call=10),
    triggers=Triggers(log=Every(n=100), eval=Every(n=1000, and_at_end=True)),
)


@enum.unique
class Preset(enum.Enum):
    """MNIST experiments."""

    _value_: ExperimentConfig[MnistTask, MnistData]

    # The reference run: ~98% test accuracy in 3000 steps.
    DEFAULT = _DEFAULT
    # A smoke test: 100 steps, a small MLP.
    TINY = attrs.evolve(
        _DEFAULT,
        task=attrs.evolve(
            _DEFAULT.task, mlp=attrs.evolve(_DEFAULT.task.mlp, hidden=(64,))
        ),
        loop=LoopConfig(num_steps=100, steps_per_call=10),
        triggers=Triggers(log=Every(n=20), eval=Every(n=100, and_at_end=True)),
    )
