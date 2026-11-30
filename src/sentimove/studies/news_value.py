"""Study 3: what does the news add beyond prices? (overnight news, publication P -> next open)

The overnight question of study 2, asked against a stronger price model and with FinBERT embeddings.

Feature sets (each a superset of "price" except "context only"):
  context only       study 2's context: timing, recent intraday returns, volatility, volume, market
  price              + daily market features (momentum, RSI, moving averages, range, 52-week high, usual
                       gap, earnings timing, the stock's usual news move): see features/market.py
  price+content      + the word-based scores of the headlines published by P (VADER, LM, FinBERT, types)
  price+emb          + FinBERT embeddings of those headlines, averaged per event and squeezed to
                       NV_PCA numbers by PCA fitted on training years only
  price+content+emb  everything
Targets: direction (beat the market by the open), size (how big the move is), large (a top-10% move,
threshold set on training years). Models: ridge and LightGBM.
Then a ranking test: each night, long the stocks with the highest predicted chance of going up and
short the lowest, scored on the real move to the open, before and after trading costs.

Three tests (`mode`):
  "dev"         walk-forward 2020-2023                               -> outputs/news_value/
  "holdout"     train before 2024, test 2024-2025 (already used)     -> outputs/news_value_holdout/
  "final_2026"  train on 2016-2025, test on Jan-Nov 2026 (run once)  -> outputs/news_value_2026/
The holdout and 2026 tests refuse to run a second time (a DONE marker in their folder).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config
from sentimove.data.calendar import to_ns
from sentimove.data.final_2026 import use_final_paths
from sentimove.evaluation.compare import day_block_bootstrap, holm, row_loss
from sentimove.evaluation.metrics import direction_scores
from sentimove.features.build import CONTENT_AT_PUBLICATION, CONTEXT, published_at
from sentimove.features.embeddings import load_all
from sentimove.features.market import MARKET, market_features
from sentimove.models import load
from sentimove.models.base import predict
from sentimove.studies.train import fit_best, load_rows, split_plan

OUT_DIRS = {"dev": "news_value", "holdout": "news_value_holdout", "final_2026": "news_value_2026"}
EMB = [f"emb_{i:02d}" for i in range(config.NV_PCA)]
SETS = {
    "context only": CONTEXT,
    "price": CONTEXT + MARKET,
    "price+content": CONTEXT + MARKET + CONTENT_AT_PUBLICATION,
    "price+emb": CONTEXT + MARKET + EMB,
    "price+content+emb": CONTEXT + MARKET + CONTENT_AT_PUBLICATION + EMB,
}
# (name, feature set being tested, feature set it must beat)
COMPARE = [("market features", "price", "context only"), ("content", "price+content", "price"),
           ("embeddings", "price+emb", "price"), ("content+embeddings", "price+content+emb", "price"),
           ("embeddings over content", "price+content+emb", "price+content")]


def event_embeddings(rows: pd.DataFrame) -> np.ndarray:
    """Average FinBERT embedding of each event's headlines published by P (NaN rows = none)."""
    ids, emb = load_all()
    where = pd.Series(np.arange(len(ids)), index=ids)
    pairs = rows[["ticker", "article_ids"]].reset_index(drop=True).explode("article_ids").dropna()
    pairs = pd.DataFrame({"row": pairs.index, "ticker": pairs["ticker"].to_numpy(), "id": pairs["article_ids"].astype("int64").to_numpy()})
    created = pd.concat([pd.read_parquet(config.NEWS_DIR / f"{t}.parquet", columns=["id", "created_at"]) for t in rows["ticker"].unique()])
    created = created.drop_duplicates("id").set_index("id")["created_at"]
    when = to_ns(created.reindex(pairs["id"]).to_numpy())
    pairs = pairs[(when <= published_at(rows.reset_index(drop=True))[pairs["row"].to_numpy()]) & pairs["id"].isin(where.index)]
    out = np.zeros((len(rows), emb.shape[1]), dtype=np.float32)
    count = np.zeros(len(rows))
    np.add.at(out, pairs["row"].to_numpy(), emb[where[pairs["id"]].to_numpy()].astype(np.float32))
    np.add.at(count, pairs["row"].to_numpy(), 1)
    out[count == 0] = np.nan
    return out / np.maximum(count, 1)[:, None]


def squeeze(emb: np.ndarray, train_idx, all_idx) -> np.ndarray:
    """PCA fitted on training rows that have headlines; applied to `all_idx`."""
    fit = emb[train_idx]
    pca = PCA(n_components=config.NV_PCA, random_state=config.SEED).fit(fit[~np.isnan(fit).any(axis=1)])
    part = emb[all_idx]
    out = np.full((len(all_idx), config.NV_PCA), np.nan)
    ok = ~np.isnan(part).any(axis=1)
    out[ok] = pca.transform(part[ok])
    return out


def run_models(rows: pd.DataFrame, emb: np.ndarray, holdout: bool) -> pd.DataFrame:
    """Forecasts of every model, feature set and target for the test rows."""
    preds = []
    for year, train_idx, test_idx in split_plan(rows, None if holdout else config.TEST_YEARS):
        both = np.concatenate([train_idx, test_idx])
        part = rows.loc[both].copy()
        part[EMB] = squeeze(emb, train_idx, both)
        train, test = part.loc[train_idx], part.loc[test_idx]
        threshold = np.percentile(train["magnitude"], config.NV_LARGE_PCT)
        large_train = train.assign(direction=(train["magnitude"] > threshold).astype(float))
        large_test = (test["magnitude"] > threshold).astype(float).to_numpy()
        keep = test[["row", "ticker", "clock_start", "direction", "magnitude", "excess_to_open"]].assign(year=year)
        for name in config.NV_MODELS:
            module = load(name)
            for set_name, columns in SETS.items():
                for task, data, label in [("direction", train, None), ("size", train, None), ("large", large_train, large_test)]:
                    kind = "size" if task == "size" else "direction"         # "large" is a yes/no question like direction
                    model, _ = fit_best(module, kind, data, columns, config.TUNE_FRACTION, config.SEED)
                    preds.append(keep.assign(task=task, model=name, features=set_name, predicted=predict(model, kind, test[columns]),
                                             label=test["direction"].to_numpy() if label is None else label))
            print(f"  {year} {name} done (train={len(train):,}, test={len(test):,})", flush=True)
    return pd.concat(preds, ignore_index=True)


def loss_rows(task: str, part: pd.DataFrame) -> np.ndarray:
    if task == "size":
        return row_loss("size", part)
    return row_loss("direction", part.assign(direction=part["label"]))


def score(preds: pd.DataFrame, compare: list | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores per task / model / feature set, and the bootstrap comparisons of `compare` (default COMPARE;
    a comparison is skipped where either feature set was not run)."""
    metrics = []
    for (task, model, features), part in preds.groupby(["task", "model", "features"]):
        row = {"task": task, "model": model, "features": features, "n": len(part)}
        if task == "size":
            row["mae"] = float(np.abs(part["magnitude"] - part["predicted"]).mean())
        else:
            row.update(direction_scores(part["label"].to_numpy(), part["predicted"].to_numpy()))
        metrics.append(row)
    comparisons = []
    for (task, model), part in preds.groupby(["task", "model"]):
        losses = {f: pd.Series(loss_rows(task, p), index=p["row"].to_numpy()).sort_index() for f, p in part.groupby("features")}
        days = part.drop_duplicates("row").set_index("row").sort_index()["clock_start"].dt.normalize().to_numpy()
        for label, new, old in compare or COMPARE:
            if new not in losses or old not in losses:
                continue
            result = day_block_bootstrap((losses[old] - losses[new]).to_numpy(), days, config.BOOTSTRAP_SAMPLES, config.SEED)
            comparisons.append({"task": task, "model": model, "comparison": label, "gain_pct": 100 * result["gain"] / losses[old].mean(), **result})
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_holm"] = comparisons.groupby("task")["p"].transform(lambda p: holm(p.to_numpy()))
    comparisons["real"] = (comparisons["p_holm"] < 0.05) & (comparisons["gain"] > 0)
    return pd.DataFrame(metrics), comparisons


def ranking(preds: pd.DataFrame) -> pd.DataFrame:
    """Each night: long the top NV_RANK_SHARE by predicted chance of going up, short the bottom; the night's
    return is the long leg's average move to the open minus the short leg's (vs the market, in %)."""
    rows = []
    for (model, features), part in preds[preds["task"] == "direction"].groupby(["model", "features"]):
        nightly = []
        for _, g in part.groupby(part["clock_start"].dt.normalize()):
            if len(g) < config.NV_MIN_PER_NIGHT:
                continue
            k = max(1, int(len(g) * config.NV_RANK_SHARE))
            g = g.sort_values("predicted")
            nightly.append(g["excess_to_open"].iloc[-k:].mean() - g["excess_to_open"].iloc[:k].mean())
        nightly = np.array(nightly)
        net = nightly - 2 * config.NV_COST_PCT
        rows.append({"model": model, "features": features, "nights": len(nightly),
                     "mean_pct": nightly.mean(), "t_stat": nightly.mean() / nightly.std(ddof=1) * np.sqrt(len(nightly)),
                     "hit_rate": (nightly > 0).mean(), "mean_after_cost_pct": net.mean(),
                     "sharpe_after_cost": net.mean() / net.std(ddof=1) * np.sqrt(252)})
    return pd.DataFrame(rows)


def run(mode: str = "dev") -> None:
    if mode not in OUT_DIRS:
        raise SystemExit(f"Unknown mode {mode!r}; choose one of {list(OUT_DIRS)}")
    out = config.OUTPUT_DIR / OUT_DIRS[mode]
    marker = out / "DONE"
    if mode != "dev" and marker.exists():
        raise SystemExit(f"This test was already run ({marker.read_text().strip()}); read the results in {out}")
    if mode == "final_2026":
        use_final_paths()
    holdout = mode != "dev"
    rows = load_rows("overnight", holdout=holdout)
    rows = pd.concat([rows, market_features(rows)], axis=1)
    emb = event_embeddings(rows)
    print(f"{len(rows):,} overnight events, {rows['ticker'].nunique()} stocks; embeddings on {(~np.isnan(emb).any(axis=1)).mean():.1%}", flush=True)
    preds = run_models(rows, emb, holdout)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "predictions.parquet", index=False)
    metrics, comparisons = score(preds)
    rank = ranking(preds)
    metrics.to_csv(out / "metrics.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    rank.to_csv(out / "ranking.csv", index=False)
    if mode != "dev":
        marker.write_text(f"run on {pd.Timestamp.now():%Y-%m-%d %H:%M}, {len(rows):,} events\n")
    pd.set_option("display.width", 220)
    for task, value in [("direction", "auroc"), ("large", "auroc"), ("size", "mae")]:
        m = metrics[metrics["task"] == task].pivot_table(index="model", columns="features", values=value)[list(SETS)]
        print(f"\n{task} ({value})\n{m.round(4).to_string()}")
    print("\n" + comparisons[["task", "model", "comparison", "gain_pct", "low", "high", "p_holm", "real"]].round(4).to_string(index=False))
    print("\nranking (long top 20% / short bottom 20% each night, % per night)\n" + rank.round(3).to_string(index=False))
