"""Neural model 1: MLP (multi-layer perceptron).

The plain neural network: the features go through two hidden layers (64 then 32 units). Each layer
takes weighted sums of its inputs and bends them with ReLU, so the network can learn curves and
combinations a linear model cannot. Dropout switches off random units while training, which stops
the network leaning on any one of them. It sees exactly the same features as the other models.
"""

import torch

from sentimove.models.torch_base import TorchModel

NAME = "mlp"
FAMILY = "neural"
GRID = [{"hidden": 64, "dropout": 0.2}]          # one setting: early stopping does the tuning


class Net(torch.nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden // 2), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden // 2, 1),
        )

    def forward(self, features, sequence=None):
        return self.layers(features).squeeze(1)


def make(task: str, params: dict, seed: int):
    return TorchModel(task, lambda n: Net(n, params["hidden"], params["dropout"]), seed)
