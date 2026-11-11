"""Linear model 2: elastic net (L1 + L2).

Same weighted sum as ridge, but half of the penalty is L1, which pushes the weights of unhelpful
features to exactly zero. What survives tells us which features the model actually uses.
"""

from sklearn.linear_model import ElasticNet, LogisticRegression

from sentimove.models.base import on_log_scale, scaled

NAME = "elastic_net"
FAMILY = "linear"
L1_SHARE = 0.5
GRID = [{"strength": 0.001}, {"strength": 0.005}, {"strength": 0.02}]


def make(task: str, params: dict, seed: int):
    if task == "direction":
        # sklearn's C is the inverse of the penalty per row; 1 / (strength * 1000) keeps the grid readable.
        model = LogisticRegression(solver="saga", l1_ratio=L1_SHARE, C=1.0 / (params["strength"] * 1000),
                                   max_iter=300, random_state=seed)
        return scaled(model)
    return on_log_scale(scaled(ElasticNet(alpha=params["strength"], l1_ratio=L1_SHARE, max_iter=5000)))


def kept_features(model, names: list[str]) -> list[str]:
    """Features whose weight is not zero in a fitted elastic net."""
    inner = model.regressor_ if hasattr(model, "regressor_") else model
    weights = inner[-1].coef_.ravel()
    return [name for name, w in zip(names, weights) if w != 0]
