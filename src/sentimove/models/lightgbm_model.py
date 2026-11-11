"""Tree model 1: LightGBM (gradient boosting).

Hundreds of small decision trees built one after another, each correcting the errors left by the
ones before. Handles missing values and odd-shaped relationships on its own, and can learn
combinations such as "earnings news AND pre-market". Small trees, a slow learning rate and large
leaves keep it from memorising noise.
"""

from lightgbm import LGBMClassifier, LGBMRegressor

from sentimove.models.base import on_log_scale

NAME = "lightgbm"
FAMILY = "trees"
GRID = [
    {"n_estimators": 200, "num_leaves": 7},
    {"n_estimators": 400, "num_leaves": 15},
    {"n_estimators": 600, "num_leaves": 31},
]
FIXED = {"learning_rate": 0.03, "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
         "colsample_bytree": 0.8, "reg_lambda": 5.0, "verbose": -1, "n_jobs": -1}


def make(task: str, params: dict, seed: int):
    if task == "direction":
        return LGBMClassifier(**FIXED, **params, random_state=seed)
    return on_log_scale(LGBMRegressor(**FIXED, **params, random_state=seed))
