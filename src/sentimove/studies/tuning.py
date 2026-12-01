"""Hyperparameter search, and changes to LightGBM's inputs, for study 4's overnight designs.

Development years only (walk-forward 2020-2023). The 2024-2025 holdout and the 2026 test were already
used once, so choosing settings by them would leak; they are not touched here.

How settings are chosen, inside each walk-forward fold (nested, so the test year stays unseen):
  - inner folds: each of the last INNER_YEARS training years is predicted from the years before it
  - Optuna (TPE sampler) tries TRIALS[model] settings; each is scored by its average inner-fold loss
    (log loss for up/down and large-move, mean absolute error for size); the current setting is tried first
  - LightGBM stops adding trees when the inner year stops improving (early stopping); the final model
    uses the median number of trees of the best setting, plus 10%, since it trains on more rows
  - the winner is refitted on the whole training period and predicts the test year

Versions compared (same folds, same features unless stated):
  current          the small fixed grid every study used so far (models/*.py GRID, train.fit_best)
  tuned            the Optuna search above
  LightGBM only, each with its own search:
  +ticker          the stock itself as a categorical input (some stocks may react differently)
  ranked           stock-level inputs replaced by their percentile among that morning's stocks
                   (Gu, Kelly and Xiu 2020 rank characteristics cross-sectionally; scale-free across years)
  pca16 / pca64    the headline embedding squeezed to 16 or 64 numbers instead of 32
  recent-weighted  older training rows count less (half-life searched between 0.5 and 8 years)
  vol-scaled       size task only: learn move / 20-day volatility, then scale back

Outputs (outputs/tuning/): parts/<design>_<model>.parquet (forecasts), parts/<design>_<model>_settings.csv.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import optuna
import pandas as pd

import config
from sentimove.data.calendar import ET
from sentimove.data.final_2026 import use_final_paths
from sentimove.evaluation.metrics import direction_scores
from sentimove.evaluation.splits import walk_forward
from sentimove.models import load
from sentimove.models.base import filled, predict, scaled
from sentimove.studies.all_news import TIMING, embed_fold, load_design
from sentimove.studies.train import fit_best

OUT = config.OUTPUT_DIR / "tuning"
DESIGNS = ["explain", "forecast"]
TASKS = ["direction", "large", "size"]
SETS = ["price", "price+news+emb"]
INNER_YEARS = 2
TRIALS = {"lightgbm": 50, "random_forest": 12, "ridge": 15, "elastic_net": 15, "mlp": 12}
VARIANT_TRIALS = 25
VARIANTS = ["+ticker", "ranked", "pca16", "pca64", "recent-weighted", "vol-scaled"]
MAX_ROUNDS = 3000
LGB_THREADS = 3                     # LightGBM threads per fit; PARALLEL fits run at once (small data)
PARALLEL = 3

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message=".*did not converge.*")              # saga at max_iter, as in models/elastic_net.py
warnings.filterwarnings("ignore", message=".*'eval_set' is deprecated.*")      # LightGBM 4.7 renamed it


# ------------------------------------------------------------------ search spaces
def lgb_space(trial, weighted=False):
    p = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
         "num_leaves": trial.suggest_int("num_leaves", 3, 63, log=True),
         "min_child_samples": trial.suggest_int("min_child_samples", 50, 2000, log=True),
         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
         "subsample": trial.suggest_float("subsample", 0.3, 1.0),
         "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
         "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
         "extra_trees": trial.suggest_categorical("extra_trees", [False, True]),
         "path_smooth": trial.suggest_float("path_smooth", 0.0, 50.0),
         "max_bin": trial.suggest_categorical("max_bin", [31, 63, 255])}
    if weighted:
        p["half_life"] = trial.suggest_float("half_life", 0.5, 8.0, log=True)
    return p


LGB_CURRENT = {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 200, "colsample_bytree": 0.8,
               "subsample": 0.8, "reg_alpha": 1e-3, "reg_lambda": 5.0, "extra_trees": False, "path_smooth": 0.0,
               "max_bin": 255}

MLP_LAYERS = {"64-32": [64, 32], "128-64": [128, 64], "256-128-64": [256, 128, 64], "128x3": [128, 128, 128]}


def space(name: str, trial, weighted=False) -> dict:
    if name == "lightgbm":
        return lgb_space(trial, weighted)
    if name == "ridge":
        return {"strength": trial.suggest_float("strength", 0.1, 1e5, log=True)}
    if name == "elastic_net":
        return {"strength": trial.suggest_float("strength", 1e-4, 0.1, log=True),
                "l1_share": trial.suggest_float("l1_share", 0.05, 1.0)}
    if name == "random_forest":
        return {"min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 2000, log=True),
                "max_features": trial.suggest_float("max_features", 0.05, 0.7),
                "max_samples": trial.suggest_float("max_samples", 0.05, 0.6)}
    if name == "mlp":
        return {"layers": trial.suggest_categorical("layers", list(MLP_LAYERS)),
                "norm": trial.suggest_categorical("norm", [False, True]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.5),
                "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)}
    raise ValueError(name)


CURRENT_FIRST = {"lightgbm": LGB_CURRENT, "ridge": {"strength": 100.0}, "elastic_net": {"strength": 0.005, "l1_share": 0.5},
                 "random_forest": {"min_samples_leaf": 200, "max_features": 0.12, "max_samples": 0.3},
                 "mlp": {"layers": "64-32", "norm": False, "dropout": 0.2, "lr": 2e-3, "weight_decay": 1e-4}}


# ------------------------------------------------------------------ building and fitting
def fit(name: str, kind: str, params: dict, X, y, w=None, val=None, rounds=None, final=False):
    """kind "direction" (a probability; also used for large moves) or "size". Size models learn log(1 + y)."""
    target = y if kind == "direction" else np.log1p(y)
    params = {k: v for k, v in params.items() if k != "half_life"}
    if name == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
        cls = LGBMClassifier if kind == "direction" else LGBMRegressor
        model = cls(n_estimators=rounds or MAX_ROUNDS, subsample_freq=1, verbose=-1, n_jobs=LGB_THREADS,
                    random_state=config.SEED, **params)
        if val is None:
            return model.fit(X, target, sample_weight=w)
        vt = val[1] if kind == "direction" else np.log1p(val[1])
        return model.fit(X, target, sample_weight=w, eval_set=[(val[0], vt)], callbacks=[early_stopping(100, verbose=False)])
    if name == "ridge":
        from sklearn.linear_model import LogisticRegression, Ridge
        m = LogisticRegression(C=1 / params["strength"], max_iter=1000) if kind == "direction" else Ridge(alpha=params["strength"])
        return scaled(m).fit(X, target)
    if name == "elastic_net":
        from sklearn.linear_model import ElasticNet, LogisticRegression
        if kind == "direction":
            m = LogisticRegression(solver="saga", l1_ratio=params["l1_share"], C=1 / (params["strength"] * 1000),
                                   max_iter=300, random_state=config.SEED)
        else:
            m = ElasticNet(alpha=params["strength"], l1_ratio=params["l1_share"], max_iter=5000)
        return scaled(m).fit(X, target)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        cls = RandomForestClassifier if kind == "direction" else RandomForestRegressor
        return filled(cls(n_estimators=200, n_jobs=-1, random_state=config.SEED, **params)).fit(X, target)
    if name == "mlp":
        from sentimove.models.mlp import Net
        from sentimove.models.torch_base import TorchModel
        build = lambda n: Net(n, MLP_LAYERS[params["layers"]], params["norm"], False, params["dropout"])
        model = TorchModel(kind, build, config.SEED, n_seeds=3 if final else 1, lr=params["lr"], weight_decay=params["weight_decay"])
        return model.fit(X, y)                      # TorchModel takes log1p itself for size
    raise ValueError(name)


def forecast(name: str, model, kind: str, X) -> np.ndarray:
    if kind == "direction":
        return model.predict_proba(X)[:, 1]
    if name == "mlp":
        return np.clip(model.predict(X), 0, None)
    return np.clip(np.expm1(model.predict(X)), 0, None)


def loss(kind: str, y, p) -> float:
    if kind == "direction":
        return direction_scores(np.asarray(y), np.asarray(p))["log_loss"]
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# ------------------------------------------------------------------ inputs
def ranked(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Stock-level inputs as percentiles among the same morning's stocks (SPY and calendar inputs unchanged)."""
    stock = [c for c in columns if c not in TIMING["overnight"] and "mkt_" not in c]
    out = table.copy()
    out[stock] = table.groupby("day")[stock].rank(pct=True)
    return out


def decay(clock: pd.Series, half_life: float) -> np.ndarray:
    age = (clock.max() - clock).dt.days.to_numpy() / 365.25
    return 0.5 ** (age / half_life)


def inner_folds(train: pd.DataFrame):
    """(fit rows, validation rows) for each of the last INNER_YEARS training years, one-day purge."""
    years = train["clock_start"].dt.tz_convert(ET).dt.year
    out = []
    for v in sorted(years.unique())[-INNER_YEARS:]:
        first = pd.Timestamp(f"{v}-01-01", tz=ET)
        out.append((train[train["clock_start"] < first - pd.Timedelta(days=1)], train[years == v]))
    return out


# ------------------------------------------------------------------ one search
def search(name: str, kind: str, train: pd.DataFrame, columns: list[str], ycol: str, scale: str | None,
           weighted: bool, n_trials: int) -> tuple[dict, int | None, float]:
    """Best settings by average inner-fold loss. Returns (settings, trees for LightGBM, best inner loss)."""
    folds = inner_folds(train)

    def objective(trial):
        params = space(name, trial, weighted)
        losses, rounds = [], []
        for f, v in folds:
            sf = f[scale].to_numpy() if scale else 1.0
            sv = v[scale].to_numpy() if scale else 1.0
            w = decay(f["clock_start"], params["half_life"]) if weighted else None
            model = fit(name, kind, params, f[columns], f[ycol].to_numpy() / sf, w, val=(v[columns], v[ycol].to_numpy() / sv))
            losses.append(loss(kind, v[ycol], forecast(name, model, kind, v[columns]) * sv))
            rounds.append(getattr(model, "best_iteration_", None) or None)
        trial.set_user_attr("rounds", rounds)
        return float(np.mean(losses))

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config.SEED, multivariate=True))
    first = dict(CURRENT_FIRST[name])
    if weighted:
        first["half_life"] = 8.0
    study.enqueue_trial(first)
    study.optimize(objective, n_trials=n_trials, n_jobs=PARALLEL if name == "lightgbm" else 1)
    best = study.best_trial
    params = space(name, optuna.trial.FixedTrial(best.params), weighted)
    rounds = [r for r in best.user_attrs["rounds"] if r]
    trees = int(np.median(rounds) * 1.1) + 1 if rounds else None
    return params, trees, best.value


# ------------------------------------------------------------------ one design, one model
def run_model(design: str, name: str) -> None:
    """Forecasts of every version of one model for one design, walk-forward 2020-2023."""
    use_final_paths()
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    path = parts / f"{design}_{name}.parquet"
    if path.exists():
        print(f"  {path.name} exists, skipped", flush=True)
        return
    table, emb, sets = load_design(design, "excess", "2024-01-01")
    assert table["clock_start"].max() < pd.Timestamp("2024-01-01", tz="UTC")      # development years only
    table["ticker_cat"] = pd.Categorical(table["ticker"], categories=sorted(table["ticker"].unique()))
    vol = "c_vol_20d" if design == "explain" else "vol_20d"
    versions = ["current", "tuned"] + (VARIANTS if name == "lightgbm" else [])
    preds, settings = [], []
    began = time.time()
    for year, train_idx, test_idx in walk_forward(table, config.TEST_YEARS):
        folds = {32: embed_fold(table, emb, train_idx, test_idx)}
        if name == "lightgbm":
            folds[16] = embed_fold(table, emb, train_idx, test_idx, 16)
            folds[64] = embed_fold(table, emb, train_idx, test_idx, 64)
        train32, test32 = folds[32]
        threshold = np.percentile(train32["magnitude"], config.NV_LARGE_PCT)
        for version in versions:
            dims = {"pca16": 16, "pca64": 64}.get(version, 32)
            train, test = folds[dims]
            train = train.assign(large=(train["magnitude"] > threshold).astype(float))
            test = test.assign(large=(test["magnitude"] > threshold).astype(float))
            if version == "ranked":
                cols = sorted({c for s in sets.values() for c in s})
                both = ranked(pd.concat([train, test]), cols)
                train, test = both.loc[train.index], both.loc[test.index]
            tasks = ["size"] if version == "vol-scaled" else TASKS
            for set_name in SETS:
                columns = list(sets[set_name])
                if dims != 32 and set_name != "price":
                    columns = [c for c in columns if not c.startswith("emb_")] + [f"emb_{i:02d}" for i in range(dims)]
                elif dims != 32:
                    continue                                   # the price set has no embeddings
                if version == "+ticker":
                    columns = columns + ["ticker_cat"]
                for task in tasks:
                    kind = "size" if task == "size" else "direction"
                    ycol = {"direction": "direction", "large": "large", "size": "magnitude"}[task]
                    t0 = time.time()
                    if version == "current":
                        module = load(name)
                        data = train if task != "large" else train.assign(direction=train["large"])
                        model, best = fit_best(module, kind, data, columns, config.TUNE_FRACTION, config.SEED)
                        p = predict(model, kind, test[columns])
                        trees, inner = None, np.nan
                    else:
                        scale = vol if version == "vol-scaled" else None
                        weighted = version == "recent-weighted"
                        n = TRIALS[name] if version == "tuned" else VARIANT_TRIALS
                        best, trees, inner = search(name, kind, train, columns, ycol, scale, weighted, n)
                        w = decay(train["clock_start"], best["half_life"]) if weighted else None
                        s_tr = train[scale].to_numpy() if scale else 1.0
                        s_te = test[scale].to_numpy() if scale else 1.0
                        model = fit(name, kind, best, train[columns], train[ycol].to_numpy() / s_tr, w, rounds=trees, final=True)
                        p = forecast(name, model, kind, test[columns]) * s_te
                    preds.append(test[["row", "ticker", "clock_start", "direction", "magnitude", "excess_to_open"]].assign(
                        year=year, design=design, task=task, model=name, version=version, features=set_name,
                        label=test[ycol].to_numpy() if task != "size" else test["direction"].to_numpy(), predicted=p))
                    settings.append({"design": design, "year": year, "model": name, "version": version, "features": set_name,
                                     "task": task, "inner_loss": inner, "trees": trees, "settings": json.dumps(best, default=str),
                                     "seconds": round(time.time() - t0, 1)})
            print(f"    {design} {name} {year} {version} done ({(time.time() - began) / 60:.1f} min)", flush=True)
    pd.DataFrame(settings).to_csv(parts / f"{design}_{name}_settings.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(path, index=False)          # written last = finished


def run_group(names: list[str]) -> None:
    for design in DESIGNS:
        for name in names:
            run_model(design, name)
