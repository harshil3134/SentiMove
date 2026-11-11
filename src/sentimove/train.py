"""Train every model on every feature set, walk-forward, and save the forecasts.

For each test year, model, feature set and task:
  1. tune:  fit each setting in the model's GRID on the older part of the training rows and score it
            on the most recent TUNE_FRACTION of training dates (never on the test year)
  2. refit: train the best setting on all training rows
  3. predict the test year
Forecasts go to outputs/models/predictions.parquet; scores per year to outputs/models/metrics.csv.
Only news events are used (control rows are for the report), and only development years.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import config
from sentimove.baselines import direction_baselines, size_baselines
from sentimove.evaluate import direction_scores, size_scores
from sentimove.features import CONTENT, CONTEXT, REACTION
from sentimove.models import NEURAL, load
from sentimove.models.base import TASKS, predict
from sentimove.splits import development_rows, walk_forward

FEATURE_SETS = {
    "context": CONTEXT,
    "context+content": CONTEXT + CONTENT,
    "context+reaction": CONTEXT + REACTION,
    "all": CONTEXT + CONTENT + REACTION,
}
TARGET_COLUMN = {"direction": "direction", "size": "magnitude"}


def tuning_split(train: pd.DataFrame, fraction: float):
    """Older rows to fit on, and the most recent `fraction` of training dates to choose settings on."""
    days = np.sort(train["clock_start"].dt.normalize().unique())
    cut = days[int(len(days) * (1 - fraction))]
    recent = train["clock_start"] >= cut
    return train[~recent], train[recent]


def loss(task: str, y: np.ndarray, predicted: np.ndarray) -> float:
    """What tuning minimises: log loss for direction, mean absolute error for size."""
    if task == "direction":
        return direction_scores(y, predicted)["log_loss"]
    return size_scores(y, predicted)["mae"]


def fit_best(module, task: str, train: pd.DataFrame, columns: list[str], fraction: float, seed: int):
    """Tune on the recent slice, then refit the winner on all of `train`. Returns (model, settings)."""
    target = TARGET_COLUMN[task]
    best = module.GRID[0]
    if len(module.GRID) > 1:
        older, recent = tuning_split(train, fraction)
        scores = []
        for params in module.GRID:
            model = module.make(task, params, seed).fit(older[columns], older[target])
            scores.append(loss(task, recent[target].to_numpy(), predict(model, task, recent[columns])))
        best = module.GRID[int(np.argmin(scores))]
    return module.make(task, best, seed).fit(train[columns], train[target]), best


def load_rows(tickers: list[str] | None = None) -> pd.DataFrame:
    table = development_rows(pd.read_parquet(config.FEATURES_PATH), config.HOLDOUT_START)
    table = table[~table["is_control"] & table["excess_60"].notna()].reset_index(drop=True)
    if tickers:
        table = table[table["ticker"].isin(tickers)].reset_index(drop=True)
    table["row"] = table.index
    return table


KEEP = ["row", "ticker", "clock_start", "session", "direction", "magnitude"]


def baseline_forecasts(table: pd.DataFrame, test_years: list[int]) -> pd.DataFrame:
    """The naive forecasts, in the same layout as model forecasts, so everything is scored on identical rows."""
    parts = []
    for year, train_idx, test_idx in walk_forward(table, test_years):
        train, test = table.loc[train_idx], table.loc[test_idx]
        keep = test[KEEP].assign(year=year)
        for task, forecasts in (("direction", direction_baselines(train, test)), ("size", size_baselines(train, test))):
            for name, values in forecasts.items():
                parts.append(keep.assign(task=task, model=name, features="none", predicted=values))
    return pd.concat(parts, ignore_index=True)


def train_models(names: list[str], test_years: list[int], tickers: list[str], parts_dir: str) -> None:
    """Train these models walk-forward and save one forecast file per model in `parts_dir`."""
    from pathlib import Path

    table = load_rows(tickers)
    began = time.time()
    for name in names:
        module = load(name)
        predictions, chosen = [], []
        for year, train_idx, test_idx in walk_forward(table, test_years):
            train, test = table.loc[train_idx], table.loc[test_idx]
            keep = test[KEEP].assign(year=year)
            for set_name in config.FEATURE_SETS:
                columns = FEATURE_SETS[set_name] + getattr(module, "EXTRA_COLUMNS", [])
                for task in TASKS:
                    model, best = fit_best(module, task, train, columns, config.TUNE_FRACTION, config.SEED)
                    predictions.append(keep.assign(task=task, model=name, features=set_name,
                                                   predicted=predict(model, task, test[columns])))
                    chosen.append({"year": year, "model": name, "features": set_name, "task": task, **best})
            print(f"  {name:14s} {year} done ({(time.time() - began) / 60:.1f} min, train={len(train):,} test={len(test):,})", flush=True)
        pd.DataFrame(chosen).to_csv(Path(parts_dir) / f"{name}_settings.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_parquet(Path(parts_dir) / f"{name}.parquet", index=False)   # written last = "finished"


def run() -> pd.DataFrame:
    import multiprocessing

    out = config.OUTPUT_DIR / "models"
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    # A model whose forecast file exists is kept, so adding a model does not retrain the others.
    todo = [m for m in config.MODELS if config.RETRAIN_ALL or not (parts / f"{m}.parquet").exists()]
    print(f"already trained: {[m for m in config.MODELS if m not in todo]}; training now: {todo}")
    # PyTorch and LightGBM cannot share a process on a Mac (see models/__init__.py): one process per group.
    groups = [[m for m in todo if m not in NEURAL], [m for m in todo if m in NEURAL]]
    for group in filter(None, groups):
        worker = multiprocessing.get_context("spawn").Process(
            target=train_models, args=(group, config.TEST_YEARS, config.TRAIN_TICKERS, str(parts)))
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise SystemExit(f"Training {group} failed (exit code {worker.exitcode}); see the output above.")
    baselines = baseline_forecasts(load_rows(config.TRAIN_TICKERS), config.TEST_YEARS)
    predictions = pd.concat([baselines, *[pd.read_parquet(parts / f"{m}.parquet") for m in config.MODELS]], ignore_index=True)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    pd.concat([pd.read_csv(parts / f"{m}_settings.csv") for m in config.MODELS], ignore_index=True).to_csv(out / "chosen_settings.csv", index=False)
    metrics = score_predictions(predictions)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(summary_table(metrics).to_string())
    return predictions


def score_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row of scores per task, model, feature set and year."""
    rows = []
    for (task, model, features, year), part in predictions.groupby(["task", "model", "features", "year"], sort=False):
        if task == "direction":
            scores = direction_scores(part["direction"].to_numpy(), part["predicted"].to_numpy())
        else:
            scores = size_scores(part["magnitude"].to_numpy(), part["predicted"].to_numpy())
        rows.append({"task": task, "model": model, "features": features, "year": year, "rows": len(part), **scores})
    return pd.DataFrame(rows)


def summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average over test years, one line per model and feature set."""
    mean = metrics.groupby(["task", "model", "features"], sort=False).mean(numeric_only=True).drop(columns=["year", "rows"])
    return mean.dropna(axis=1, how="all").round(4)
