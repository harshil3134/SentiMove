"""The forecasts any model has to beat, scored walk-forward on news events.

Direction   "always the training share of up moves" (a coin flip), and "same sign as the last 30 minutes".
Size        the typical move in training: one number overall, per stock and session, and scaled by
            the stock's recent volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from sentimove.evaluation.metrics import direction_scores, size_scores
from sentimove.evaluation.splits import development_rows, walk_forward


def direction_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    share = train["direction"].mean()
    momentum = np.where(test["pre_ret_30"].fillna(0) > 0, 0.55, 0.45)
    return {"coin_flip": np.full(len(test), share), "last_30min_sign": momentum}


def size_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    overall = train["magnitude"].median()
    by_group = train.groupby(["ticker", "session"])["magnitude"].median()
    keys = pd.MultiIndex.from_frame(test[["ticker", "session"]])
    per_group = by_group.reindex(keys).fillna(overall).to_numpy()
    # Typical move as a multiple of the stock's 20-day volatility, learned per session.
    ratio = (train["magnitude"] / train["vol_20d"]).replace([np.inf, -np.inf], np.nan).groupby(train["session"]).median()
    scaled = (test["session"].map(ratio) * test["vol_20d"]).fillna(pd.Series(per_group, index=test.index)).to_numpy()
    return {"overall_median": np.full(len(test), overall), "stock_session_median": per_group, "volatility_scaled": scaled}


def run() -> pd.DataFrame:
    table = development_rows(pd.read_parquet(config.FEATURES_PATH), config.HOLDOUT_START)
    table = table[~table["is_control"] & table["excess_60"].notna()].reset_index(drop=True)
    results = []
    for year, train_idx, test_idx in walk_forward(table, config.TEST_YEARS):
        train, test = table.loc[train_idx], table.loc[test_idx]
        for name, prob in direction_baselines(train, test).items():
            results.append({"target": "direction", "model": name, "year": year, "rows": len(test),
                            **direction_scores(test["direction"].to_numpy(), prob)})
        sizes = size_baselines(train, test)
        for name, pred in sizes.items():
            results.append({"target": "magnitude", "model": name, "year": year, "rows": len(test),
                            **size_scores(test["magnitude"].to_numpy(), pred, sizes["overall_median"])})
    results = pd.DataFrame(results)
    out = config.OUTPUT_DIR / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "metrics.csv", index=False)
    summary = results.drop(columns="year").groupby(["target", "model"], sort=False).mean(numeric_only=True).dropna(axis=1, how="all").round(4)
    print("Average over test years", config.TEST_YEARS, "(news events with a 60-minute target):")
    print(summary.to_string())
    return results
