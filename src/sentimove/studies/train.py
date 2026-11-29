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
from sentimove.evaluation.baselines import direction_baselines, size_baselines
from sentimove.evaluation.metrics import direction_scores, size_scores
from sentimove.features.build import CONTENT, CONTENT_AT_PUBLICATION, CONTEXT, REACTION
from sentimove.models import NEURAL, load
from sentimove.models.base import TASKS, predict
from sentimove.evaluation.splits import development_rows, holdout_split, walk_forward

FEATURE_SET_NAMES = ["context", "context+content", "context+reaction", "all"]


def feature_columns(study: str, set_name: str) -> list[str]:
    """Columns of a feature set. "content" means the study's own content block (see STUDIES)."""
    groups = {"context": CONTEXT, "content": STUDIES[study]["content"], "reaction": REACTION}
    parts = ["context", "content", "reaction"] if set_name == "all" else set_name.split("+")
    return [column for part in parts for column in groups[part]]


TARGET_COLUMN = {"direction": "direction", "size": "magnitude"}

# What is being predicted. Every study fills the same two columns, `direction` (1 = beat the market)
# and `magnitude` (size of the move vs the market, in %), so models, scores and tests stay shared.
STUDIES = {
    # The 60 minutes after the clock start, for all news. Prediction made at the clock start.
    "intraday": {"out": "models", "sessions": ("regular", "pre", "after"), "excess": "excess_60",
                 "content": CONTENT, "feature_sets": None},  # None = config.FEATURE_SETS
    # News outside trading hours: from the last price known at publication to the next open.
    # Prediction made at publication, so the reaction features (publication -> clock start) are left
    # out: they ARE most of the target.
    # Content comes only from articles already published at that moment (CONTENT_AT_PUBLICATION).
    "overnight": {"out": "overnight", "sessions": ("pre", "after"), "excess": "excess_to_open",
                  "content": CONTENT_AT_PUBLICATION, "feature_sets": ["context", "context+content"]},
}


def study_feature_sets(study: str) -> list[str]:
    return STUDIES[study]["feature_sets"] or list(config.FEATURE_SETS)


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


def load_rows(study: str = "intraday", tickers: list[str] | None = None, holdout: bool = False) -> pd.DataFrame:
    """News events that have this study's target. Development years only, unless `holdout` is set."""
    spec = STUDIES[study]
    table = pd.read_parquet(config.FEATURES_PATH)
    if not holdout:
        table = development_rows(table, config.HOLDOUT_START)
    keep = ~table["is_control"] & table[spec["excess"]].notna() & table["session"].isin(spec["sessions"])
    table = table[keep].reset_index(drop=True)
    if tickers:
        table = table[table["ticker"].isin(tickers)].reset_index(drop=True)
    table["direction"] = (table[spec["excess"]] > 0).astype(float)
    table["magnitude"] = table[spec["excess"]].abs()
    table["row"] = table.index
    return table


KEEP = ["row", "ticker", "clock_start", "session", "direction", "magnitude"]


def split_plan(table: pd.DataFrame, test_years: list[int] | None):
    """Walk-forward over `test_years`, or the single holdout split when `test_years` is None."""
    if test_years is None:
        return holdout_split(table, config.HOLDOUT_START)
    return walk_forward(table, test_years)


def test_block(test: pd.DataFrame, label) -> pd.DataFrame:
    """Identity columns of the test rows. In the holdout, `year` is each row's own calendar year."""
    year = test["clock_start"].dt.tz_convert("America/New_York").dt.year if label == "holdout" else label
    return test[KEEP].assign(year=year)


def baseline_forecasts(table: pd.DataFrame, test_years: list[int] | None) -> pd.DataFrame:
    """The naive forecasts, in the same layout as model forecasts, so everything is scored on identical rows."""
    parts = []
    for year, train_idx, test_idx in split_plan(table, test_years):
        train, test = table.loc[train_idx], table.loc[test_idx]
        keep = test_block(test, year)
        for task, forecasts in (("direction", direction_baselines(train, test)), ("size", size_baselines(train, test))):
            for name, values in forecasts.items():
                parts.append(keep.assign(task=task, model=name, features="none", predicted=values))
    return pd.concat(parts, ignore_index=True)


def train_models(names: list[str], test_years: list[int] | None, tickers: list[str], parts_dir: str,
                 study: str = "intraday") -> None:
    """Train these models and save one forecast file per model in `parts_dir`.
    `test_years` = the walk-forward years, or None for the single holdout split."""
    from pathlib import Path

    table = load_rows(study, tickers, holdout=test_years is None)
    began = time.time()
    for name in names:
        module = load(name)
        predictions, chosen = [], []
        for year, train_idx, test_idx in split_plan(table, test_years):
            train, test = table.loc[train_idx], table.loc[test_idx]
            keep = test_block(test, year)
            for set_name in study_feature_sets(study):
                columns = feature_columns(study, set_name) + getattr(module, "EXTRA_COLUMNS", [])
                for task in TASKS:
                    model, best = fit_best(module, task, train, columns, config.TUNE_FRACTION, config.SEED)
                    predictions.append(keep.assign(task=task, model=name, features=set_name,
                                                   predicted=predict(model, task, test[columns])))
                    chosen.append({"year": year, "model": name, "features": set_name, "task": task, **best})
            print(f"  {name:14s} {year} done ({(time.time() - began) / 60:.1f} min, train={len(train):,} test={len(test):,})", flush=True)
        pd.DataFrame(chosen).to_csv(Path(parts_dir) / f"{name}_settings.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_parquet(Path(parts_dir) / f"{name}.parquet", index=False)   # written last = "finished"


def train_and_score(out, test_years: list[int] | None, study: str = "intraday") -> pd.DataFrame:
    """Train whatever is missing in `out`/parts, then gather forecasts, settings and scores there."""
    import multiprocessing

    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    # A model whose forecast file exists is kept, so adding a model does not retrain the others.
    todo = [m for m in config.MODELS if config.RETRAIN_ALL or not (parts / f"{m}.parquet").exists()]
    print(f"already trained: {[m for m in config.MODELS if m not in todo]}; training now: {todo}")
    # PyTorch and LightGBM cannot share a process on a Mac (see models/__init__.py): one process per group.
    groups = [[m for m in todo if m not in NEURAL], [m for m in todo if m in NEURAL]]
    for group in filter(None, groups):
        worker = multiprocessing.get_context("spawn").Process(
            target=train_models, args=(group, test_years, config.TRAIN_TICKERS, str(parts), study))
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise SystemExit(f"Training {group} failed (exit code {worker.exitcode}); see the output above.")
    baselines = baseline_forecasts(load_rows(study, config.TRAIN_TICKERS, holdout=test_years is None), test_years)
    predictions = pd.concat([baselines, *[pd.read_parquet(parts / f"{m}.parquet") for m in config.MODELS]], ignore_index=True)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    pd.concat([pd.read_csv(parts / f"{m}_settings.csv") for m in config.MODELS], ignore_index=True).to_csv(out / "chosen_settings.csv", index=False)
    metrics = score_predictions(predictions)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(summary_table(metrics).to_string())
    return predictions


def run(study: str = "intraday") -> pd.DataFrame:
    """Walk-forward 2020-2023 for one study ("intraday" or "overnight")."""
    print(f"study: {study}")
    return train_and_score(config.OUTPUT_DIR / STUDIES[study]["out"], config.TEST_YEARS, study)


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
