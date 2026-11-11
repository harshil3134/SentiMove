"""Linear model 1: ridge (L2).

A weighted sum of the features. The L2 penalty shrinks all weights toward zero, which keeps the
model stable when features are noisy or overlap. Direction uses logistic regression (a weighted
sum pushed through an S-curve to give a probability); size uses ridge regression.
"""

from sklearn.linear_model import LogisticRegression, Ridge

from sentimove.models.base import on_log_scale, scaled

NAME = "ridge"
FAMILY = "linear"
# "strength" = how hard weights are shrunk. Bigger = simpler model.
GRID = [{"strength": 1.0}, {"strength": 10.0}, {"strength": 100.0}, {"strength": 1000.0}]


def make(task: str, params: dict, seed: int):
    if task == "direction":
        return scaled(LogisticRegression(C=1.0 / params["strength"], max_iter=500))
    return on_log_scale(scaled(Ridge(alpha=params["strength"])))
