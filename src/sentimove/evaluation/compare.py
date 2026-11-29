"""Is one forecast really better than another, or is the gap luck?

Each comparison takes two forecasts for the same rows and looks at the difference in error:
log loss for direction, absolute error for size. Rows on the same day are not independent (one
market mood moves many stocks), so whole days are resampled together (a day-block bootstrap).
With many comparisons some will look good by chance, so the p-values get a Holm correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

# (name of the comparison, feature set being tested, feature set it must beat)
COMPARISONS = [
    ("content, given context", "context+content", "context"),
    ("reaction, given context", "context+reaction", "context"),
    ("content, given context and reaction", "all", "context+reaction"),
]
REFERENCE = {"direction": "coin_flip", "size": "stock_session_median"}


def row_loss(task: str, part: pd.DataFrame) -> np.ndarray:
    if task == "direction":
        p = np.clip(part["predicted"].to_numpy(), 1e-6, 1 - 1e-6)
        y = part["direction"].to_numpy()
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.abs(part["magnitude"].to_numpy() - part["predicted"].to_numpy())


def day_block_bootstrap(gain: np.ndarray, days: np.ndarray, samples: int, seed: int) -> dict:
    """`gain` = error of the reference minus error of the candidate, per row (positive = candidate better).

    Returns the mean gain, a 95% range, and a two-sided p-value for "the true gain is zero".
    """
    codes, _ = np.unique(days, return_inverse=True)
    n_days = len(codes)
    day_sum = np.bincount(_, weights=gain, minlength=n_days)
    day_n = np.bincount(_, minlength=n_days)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_days, size=(samples, n_days))
    means = day_sum[pick].sum(axis=1) / day_n[pick].sum(axis=1)
    observed = gain.mean()
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"gain": observed, "low": np.quantile(means, 0.025), "high": np.quantile(means, 0.975),
            "p": float(min(1.0, max(p, 1.0 / samples)))}


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down correction: p-values adjusted for the number of comparisons made."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p_values[order])
    out = np.empty(m)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def compare_all(predictions: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    predictions = predictions.sort_values("row")
    rows = []
    for task, by_task in predictions.groupby("task"):
        losses = {key: pd.Series(row_loss(task, part), index=part["row"].to_numpy())
                  for key, part in by_task.groupby(["model", "features"])}
        days = by_task.drop_duplicates("row").set_index("row")["clock_start"].dt.normalize()
        models = [m for m in by_task["model"].unique() if (m, "context") in losses]
        richest = lambda m: next(f for f in ("all", "context+content", "context+reaction", "context") if (m, f) in losses)
        pairs = [(m, "vs baseline", (m, richest(m)), (REFERENCE[task], "none")) for m in models]
        pairs += [(m, name, (m, new), (m, old)) for m in models for name, new, old in COMPARISONS
                  if (m, new) in losses and (m, old) in losses]
        for model, name, candidate, reference in pairs:
            gain = (losses[reference] - losses[candidate]).to_numpy()
            result = day_block_bootstrap(gain, days.loc[losses[candidate].index].to_numpy(), samples, seed)
            base = losses[reference].mean()
            rows.append({"task": task, "model": model, "comparison": name, "reference_error": base,
                         "gain_pct": 100 * result["gain"] / base, **result})
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby("task")["p"].transform(lambda p: holm(p.to_numpy()))
    table["real"] = (table["p_holm"] < 0.05) & (table["gain"] > 0)
    return table


def run(study: str = "intraday") -> pd.DataFrame:
    from sentimove.studies.train import STUDIES
    out = config.OUTPUT_DIR / STUDIES[study]["out"]
    predictions = pd.read_parquet(out / "predictions.parquet")
    table = compare_all(predictions, config.BOOTSTRAP_SAMPLES, config.SEED)
    table.to_csv(out / "comparisons.csv", index=False)
    show = table[["task", "model", "comparison", "gain_pct", "p_holm", "real"]].round({"gain_pct": 2, "p_holm": 4})
    print("gain_pct = how much error the first forecast removes, in % of the second's error (positive = better)")
    print(show.to_string(index=False))
    return table
