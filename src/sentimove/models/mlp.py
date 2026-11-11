"""Neural model 1: MLP (multi-layer perceptron).

The plain neural network: the features pass through a stack of hidden layers, and each layer
takes weighted sums of its inputs and bends them with ReLU, so the network can learn curves and
combinations a linear model cannot. It sees exactly the same features as the other models.

The structure is set by one entry of GRID:
    layers        width of each hidden layer, e.g. [128, 64] = two hidden layers
    norm          batch normalisation after each layer: rescales the layer's outputs to a steady
                  range, which keeps deeper networks trainable
    residual      skip connections: a layer whose input and output have the same width ADDS its
                  result to its input instead of replacing it, so a deep network can fall back to
                  behaving like a shallow one
    dropout       share of units switched off at random while training (guards against memorising)
    lr            learning rate (optional; default 0.002)
    weight_decay  pull of all weights toward zero (optional; default 0.0001)
Tuning tries every entry and keeps the one that does best on the most recent slice of the training
rows. The first entry is the original small network, so "bigger is not better" is a possible answer.
"""

import torch

from sentimove.models.torch_base import TorchModel

NAME = "mlp"
FAMILY = "neural"
GRID = [
    {"layers": [64, 32], "norm": False, "residual": False, "dropout": 0.2},                     # the original
    {"layers": [128, 64], "norm": True, "residual": False, "dropout": 0.2},                     # wider + normalisation
    {"layers": [128, 128, 128], "norm": True, "residual": True, "dropout": 0.3},                # deeper, with skips
    {"layers": [256, 128, 64], "norm": True, "residual": False, "dropout": 0.4, "weight_decay": 1e-3},   # big, held back hard
]


class Block(torch.nn.Module):
    """One hidden layer: weighted sums -> (normalise) -> ReLU -> dropout, with an optional skip."""

    def __init__(self, n_in: int, n_out: int, norm: bool, residual: bool, dropout: float):
        super().__init__()
        steps = [torch.nn.Linear(n_in, n_out)]
        if norm:
            steps.append(torch.nn.BatchNorm1d(n_out))
        steps += [torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        self.steps = torch.nn.Sequential(*steps)
        self.skip = residual and n_in == n_out          # a skip needs matching widths

    def forward(self, x):
        return x + self.steps(x) if self.skip else self.steps(x)


class Net(torch.nn.Module):
    def __init__(self, n_features: int, layers: list[int], norm: bool, residual: bool, dropout: float):
        super().__init__()
        widths = [n_features, *layers]
        self.blocks = torch.nn.Sequential(*[Block(a, b, norm, residual, dropout) for a, b in zip(widths, widths[1:])])
        self.out = torch.nn.Linear(widths[-1], 1)

    def forward(self, features, sequence=None):
        return self.out(self.blocks(features)).squeeze(1)


def make(task: str, params: dict, seed: int):
    build = lambda n: Net(n, params["layers"], params["norm"], params["residual"], params["dropout"])
    return TorchModel(task, build, seed, lr=params.get("lr", 2e-3), weight_decay=params.get("weight_decay", 1e-4))
