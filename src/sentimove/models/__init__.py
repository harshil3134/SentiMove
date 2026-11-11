"""One file per model. `load(name)` imports a model's file only when it is needed.

Why not import them all here: on a Mac, PyTorch and LightGBM each bring their own copy of the
OpenMP threading library, and a process that loads both crashes. So the neural models and the
other models are never loaded into the same process (see train.py, which trains each group in
its own process).
"""

from importlib import import_module

MODEL_FILES = {
    "ridge": "ridge",
    "elastic_net": "elastic_net",
    "lightgbm": "lightgbm_model",
    "random_forest": "random_forest",
    "mlp": "mlp",
    "gru": "gru",
}
NEURAL = ("mlp", "gru")          # these need PyTorch


def load(name: str):
    return import_module(f"sentimove.models.{MODEL_FILES[name]}")
