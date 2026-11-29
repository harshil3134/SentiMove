"""Neural model 2: GRU on the price path, joined with the features.

The other five models see the price before the news only as a few summary numbers (the return
over 5, 30 and 60 minutes). This one also reads the last 12 five-minute bars one at a time, each
as (return, volume). A GRU is a small recurrent network: it carries a memory from bar to bar, so
it can pick up the shape of the path (a steady drift, a spike that is fading, volume building).
Its final memory (16 numbers) is joined with the ordinary features and passed through one hidden
layer. If this model beats the MLP, the shape of the path matters; if not, the summaries suffice.
"""

import torch

from sentimove.features.build import SEQUENCE_STEPS
from sentimove.models.torch_base import TorchModel

NAME = "gru"
FAMILY = "neural"
GRID = [{"memory": 16, "hidden": 32, "dropout": 0.2}]
# Columns this model needs on top of whichever feature set it is given.
EXTRA_COLUMNS = [c for step in SEQUENCE_STEPS for c in step]


class Net(torch.nn.Module):
    def __init__(self, n_features: int, memory: int, hidden: int, dropout: float):
        super().__init__()
        self.gru = torch.nn.GRU(input_size=len(SEQUENCE_STEPS[0]), hidden_size=memory, batch_first=True)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(n_features + memory, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, features, sequence):
        _, last_memory = self.gru(sequence)                       # shape (1, rows, memory)
        return self.head(torch.cat([features, last_memory[0]], dim=1)).squeeze(1)


def make(task: str, params: dict, seed: int):
    build = lambda n: Net(n, params["memory"], params["hidden"], params["dropout"])
    return TorchModel(task, build, seed, sequence_columns=SEQUENCE_STEPS)
