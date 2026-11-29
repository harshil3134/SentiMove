"""Scores. Direction: AUROC, accuracy, log loss. Size of move: mean absolute error (MAE) and skill,
the share of a reference forecast's error that a model removes (0 = no better, 1 = perfect)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def direction_scores(y: np.ndarray, prob_up: np.ndarray) -> dict:
    prob_up = np.clip(prob_up, 1e-6, 1 - 1e-6)
    auroc = roc_auc_score(y, prob_up) if len(np.unique(y)) == 2 and np.ptp(prob_up) > 0 else 0.5
    return {"auroc": auroc, "accuracy": float(np.mean((prob_up > 0.5) == (y == 1))), "log_loss": log_loss(y, prob_up, labels=[0, 1])}


def size_scores(y: np.ndarray, predicted: np.ndarray, reference: np.ndarray | None = None) -> dict:
    mae = float(np.mean(np.abs(y - predicted)))
    scores = {"mae": mae}
    if reference is not None:
        scores["skill"] = 1 - mae / float(np.mean(np.abs(y - reference)))
    return scores
