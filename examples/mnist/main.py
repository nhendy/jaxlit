"""Train an MNIST classifier.

    uv run python -m examples.mnist.main --workdir=/tmp/jaxlit/mnist
    uv run python -m examples.mnist.main --preset=tiny --workdir=/tmp/jaxlit/tiny
    uv run python -m examples.mnist.main --workdir=/tmp/jaxlit/mnist \\
        --set=data.batch_size=256 --set=loop.num_steps=6000

A rerun with the same workdir resumes from its latest checkpoint.
"""

from examples.mnist.presets import Preset
from jaxlit import cli

if __name__ == "__main__":
    cli.main(Preset)
