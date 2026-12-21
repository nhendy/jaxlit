import attrs
import optax
from attrs import validators as v

from examples.mnist.task import Classifier, MnistTask
from jaxlit.config import ExperimentConfig, LoopConfig
from jaxlit.model import LinenModel
from jaxlit.nn.mlp import MLPConfig
from jaxlit.optim import AdamW, OptimConfig, WarmupCosine


@attrs.frozen(kw_only=True)
class MnistConfig:
    """MNIST classification with an MLP."""

    # The classifier's hidden layers.
    mlp: MLPConfig = MLPConfig(hidden=(512, 256), norm="layer", activation="relu")
    # Training examples per batch, per process.
    batch_size: int = attrs.field(default=128, validator=v.gt(0))
    # Eval examples per batch, per process.
    eval_batch_size: int = attrs.field(default=1000, validator=v.gt(0))

    def make(self, tx: optax.GradientTransformation) -> MnistTask:
        """Build the task this config describes.

        Args:
          tx: the optimizer, built from the experiment's `OptimConfig`.

        Returns:
          The task, with a `Classifier` over `mlp`.
        """
        return MnistTask(model=LinenModel(module=Classifier(mlp=self.mlp)), tx=tx)


def default(workdir: str, num_steps: int = 3000) -> ExperimentConfig[MnistConfig]:
    """The reference MNIST experiment.

    AdamW with peak lr 2e-3, linear warmup over 10% of the steps (at most
    200), then cosine decay to 0; 10 steps per compiled call.

    Args:
      workdir: directory for logs and checkpoints.
      num_steps: train steps.

    Returns:
      The complete experiment config.
    """
    return ExperimentConfig(
        task=MnistConfig(),
        loop=LoopConfig(num_steps=num_steps, steps_per_call=10),
        optim=OptimConfig(
            optimizer=AdamW(
                lr=WarmupCosine(
                    peak=2e-3,
                    warmup_steps=min(200, num_steps // 10),
                    decay_steps=num_steps,
                )
            )
        ),
        workdir=workdir,
    )
