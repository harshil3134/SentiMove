"""Tree model 2: random forest (bagging).

Hundreds of deep decision trees, each grown on a random sample of rows and features, then
averaged. Where LightGBM builds trees that fix each other's errors, a forest builds independent
trees and lets the averaging cancel their noise. If both agree, the result is not an accident of
one method.
"""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sentimove.models.base import filled, on_log_scale

NAME = "random_forest"
FAMILY = "trees"
# min_samples_leaf = fewest rows allowed in a leaf. Bigger = smoother, less overfitting.
GRID = [{"min_samples_leaf": 50}, {"min_samples_leaf": 200}]
FIXED = {"n_estimators": 150, "max_features": "sqrt", "max_samples": 0.3, "n_jobs": -1}


def make(task: str, params: dict, seed: int):
    if task == "direction":
        return filled(RandomForestClassifier(**FIXED, **params, random_state=seed))
    return on_log_scale(filled(RandomForestRegressor(**FIXED, **params, random_state=seed)))
