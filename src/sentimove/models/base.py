"""Shared pieces every model file uses.

Each model file (ridge.py, elastic_net.py, lightgbm_model.py, random_forest.py) defines:
    NAME    short name used in config and result tables
    FAMILY  "linear", "trees" or "neural"
    GRID    the few settings tried during tuning (a list of dicts)
    make(task, params, seed)  ->  an untrained model with .fit(X, y)

`task` is "direction" (up or down: the model gives a probability of up) or "size" (how big the
move is, in percent). `predict` below turns either kind of model into one array of forecasts.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

TASKS = ("direction", "size")


def _clip(X):
    return np.clip(X, -5, 5)


def scaled(estimator):
    """For models that need tidy inputs (linear, neural): fill gaps with the training median, put
    every feature on the same scale, and cap extreme values at 5 standard deviations.
    All three steps are learned from training rows only."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), FunctionTransformer(_clip), estimator)


def filled(estimator):
    """For models that only need gaps filled (random forest)."""
    return make_pipeline(SimpleImputer(strategy="median"), estimator)


def on_log_scale(regressor):
    """Size models learn log(1 + move) and are converted back, so a few huge moves do not dominate."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def predict(model, task: str, X) -> np.ndarray:
    """Probability of an up move for "direction"; predicted size of the move (>= 0) for "size"."""
    if task == "direction":
        return model.predict_proba(X)[:, 1]
    return np.clip(model.predict(X), 0, None)
