"""Does the news add forecasting power beyond prices? The overnight study (publication -> next open),
all stocks. MODE picks the test: walk-forward 2020-2023 ("dev"), the 2024-2025 holdout ("holdout"),
or the one-time final test on 2026 ("final_2026": train on 2016-2025, test on 2026; needs
scripts/download_2026.py and scripts/build_2026.py first, and refuses to run twice).
Run with `python scripts/embed_headlines.py` once, then `python scripts/news_value.py`.

Feature sets (each a superset of "price" except "price (old)"):
  price (old)        the main study's context: timing, recent intraday returns, volatility, volume, market
  price              + daily market features (momentum, RSI, moving averages, range, 52-week high, usual gap,
                       earnings timing, the stock's usual news move): see sentimove/market_features.py
  price+content      + the word-based scores of headlines published by P (VADER, LM, FinBERT, types, counts)
  price+emb          + FinBERT embeddings of those headlines, averaged per event, squeezed to N_PCA numbers
                       by PCA fitted on training years only
  price+content+emb  everything
  price+content+ft   price+content + the fine-tuned FinBERT's three scores (USE_FT; run
                       scripts/finetune_finbert.py first). Each row's score comes from the model of its
                       own year, trained only on earlier years, so training rows carry honest scores too.
  price+content+emb+ft  everything plus the fine-tuned scores
Targets: direction (beat the market by the open), size (how big the move is), large (a top-10% move,
threshold set on training years). Then a ranking test: each night, long the stocks with the highest
predicted chance of going up and short the lowest, scored on the real move to the open.
Output: outputs/news_value/metrics.csv, comparisons.csv, ranking.csv, predictions.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import config
from embed_headlines import load_all
from sentimove.compare import day_block_bootstrap, holm, row_loss
from sentimove.evaluate import direction_scores
from sentimove.features import CONTENT_AT_P, CONTEXT, published_at
from sentimove.final_2026 import FINAL_DIR, FINAL_START, use_final_paths
from sentimove.market_calendar import to_ns
from sentimove.market_features import MARKET, market_features
from sentimove.models import load
from sentimove.models.base import predict
from sentimove.train import fit_best, load_rows, split_plan

# ------------------------------------------------------------------ settings
MODELS = ["ridge", "lightgbm"]
N_PCA = 32
LARGE_PCT = 90                     # "large move" = above this percentile of training moves
RANK_SHARE = 0.2                   # long the top 20% of each night, short the bottom 20%
MIN_PER_NIGHT = 10                 # nights with fewer events are skipped by the ranking test
COST_PCT = 0.10                    # trading cost per leg, round trip, in % (5 bp in + 5 bp out)
MODE = "dev"                         # "dev" (2020-2023 walk-forward), "holdout" (2024-2025), "final_2026" (once)
USE_FT = False                     # add the fine-tuned FinBERT scores (scripts/finetune_finbert.py)
EMB_MODEL = "finbert"                 # which embeddings (see MODELS in scripts/embed_headlines.py)
HOLDOUT = MODE != "dev"            # train on everything before the test period, test once
OUT = config.OUTPUT_DIR / ({"dev": "news_value", "holdout": "news_value_holdout", "final_2026": "news_value_2026"}[MODE]
                           + ("" if EMB_MODEL == "finbert" else f"_{EMB_MODEL}") + ("_ft" if USE_FT else ""))
FT = ["ft_up", "ft_size", "ft_large"]
EMB = [f"emb_{i:02d}" for i in range(N_PCA)]
SETS = {
    "price (old)": CONTEXT,
    "price": CONTEXT + MARKET,
    "price+content": CONTEXT + MARKET + CONTENT_AT_P,
    "price+emb": CONTEXT + MARKET + EMB,
    "price+content+emb": CONTEXT + MARKET + CONTENT_AT_P + EMB,
}
if USE_FT:
    SETS["price+content+ft"] = CONTEXT + MARKET + CONTENT_AT_P + FT
    SETS["price+content+emb+ft"] = CONTEXT + MARKET + CONTENT_AT_P + EMB + FT
COMPARE = [("market features", "price", "price (old)"), ("content", "price+content", "price"),
           ("embeddings", "price+emb", "price"), ("content+embeddings", "price+content+emb", "price"),
           ("embeddings over content", "price+content+emb", "price+content")]
if USE_FT:
    COMPARE += [("fine-tuned over content", "price+content+ft", "price+content"),
                ("fine-tuned vs embeddings", "price+content+ft", "price+content+emb"),
                ("fine-tuned over content+emb", "price+content+emb+ft", "price+content+emb")]


def fine_tuned_scores(rows: pd.DataFrame) -> pd.DataFrame:
    """FT columns for each row (same order); NaN for years the fine-tuning script did not score."""
    import finetune_finbert
    folder = (FINAL_DIR if MODE == "final_2026" else config.DATA_DIR / "processed") / "finetune"
    files = sorted(folder.glob("year_*.parquet"))
    if not files:
        raise SystemExit(f"No fine-tuned scores in {folder}: run scripts/finetune_finbert.py"
                         + (" with FINAL = True" if MODE == "final_2026" else ""))
    years = sorted(int(f.stem[5:]) for f in files)
    test_years = list(config.TEST_YEARS) if MODE == "dev" else [int(FINAL_START[:4])]
    missing = [y for y in test_years if y not in years]
    if missing:
        raise SystemExit(f"Fine-tuned scores missing for test years {missing} in {folder}")
    scores = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    out = rows[["ticker", "clock_start"]].merge(scores, on=["ticker", "clock_start"], how="left")
    print(f"fine-tuned scores for years {years[0]}-{years[-1]}, on {out['ft_up'].notna().mean():.1%} of rows", flush=True)
    return out[finetune_finbert.FT].set_index(rows.index)


def event_embeddings(rows: pd.DataFrame) -> np.ndarray:
    """Average FinBERT embedding of each event's headlines published by P (NaN rows = none)."""
    ids, emb = load_all(EMB_MODEL)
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
    pca = PCA(n_components=N_PCA, random_state=config.SEED).fit(fit[~np.isnan(fit).any(axis=1)])
    part = emb[all_idx]
    out = np.full((len(all_idx), N_PCA), np.nan)
    ok = ~np.isnan(part).any(axis=1)
    out[ok] = pca.transform(part[ok])
    return out


def run_models(rows: pd.DataFrame, emb: np.ndarray) -> pd.DataFrame:
    preds = []
    for year, train_idx, test_idx in split_plan(rows, None if HOLDOUT else config.TEST_YEARS):
        both = np.concatenate([train_idx, test_idx])
        part = rows.loc[both].copy()
        part[EMB] = squeeze(emb, train_idx, both)
        train, test = part.loc[train_idx], part.loc[test_idx]
        threshold = np.percentile(train["magnitude"], LARGE_PCT)
        large_train = train.assign(direction=(train["magnitude"] > threshold).astype(float))
        large_test = (test["magnitude"] > threshold).astype(float).to_numpy()
        keep = test[["row", "ticker", "clock_start", "direction", "magnitude", "excess_to_open"]].assign(year=year)
        for name in MODELS:
            module = load(name)
            for set_name, columns in SETS.items():
                for task, data, label in [("direction", train, None), ("size", train, None), ("large", large_train, large_test)]:
                    model, _ = fit_best(module, "size" if task == "size" else "direction", data, columns, config.TUNE_FRACTION, config.SEED)
                    p = predict(model, "size" if task == "size" else "direction", test[columns])
                    preds.append(keep.assign(task=task, model=name, features=set_name, predicted=p,
                                             label=test["direction"].to_numpy() if label is None else label))
            print(f"  {year} {name} done (train={len(train):,}, test={len(test):,})", flush=True)
    return pd.concat(preds, ignore_index=True)


def loss_rows(task: str, part: pd.DataFrame) -> np.ndarray:
    if task == "size":
        return row_loss("size", part)
    return row_loss("direction", part.assign(direction=part["label"]))


def score(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        for label, new, old in COMPARE:
            result = day_block_bootstrap((losses[old] - losses[new]).to_numpy(), days, config.BOOTSTRAP_SAMPLES, config.SEED)
            comparisons.append({"task": task, "model": model, "comparison": label, "gain_pct": 100 * result["gain"] / losses[old].mean(), **result})
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_holm"] = comparisons.groupby("task")["p"].transform(lambda p: holm(p.to_numpy()))
    comparisons["real"] = (comparisons["p_holm"] < 0.05) & (comparisons["gain"] > 0)
    return pd.DataFrame(metrics), comparisons


def ranking(preds: pd.DataFrame) -> pd.DataFrame:
    """Each night: long the top RANK_SHARE by predicted chance of going up, short the bottom; the night's
    return is the long leg's average move to the open minus the short leg's (vs the market, in %)."""
    rows = []
    for (model, features), part in preds[preds["task"] == "direction"].groupby(["model", "features"]):
        nightly = []
        for night, g in part.groupby(part["clock_start"].dt.normalize()):
            if len(g) < MIN_PER_NIGHT:
                continue
            k = max(1, int(len(g) * RANK_SHARE))
            g = g.sort_values("predicted")
            nightly.append(g["excess_to_open"].iloc[-k:].mean() - g["excess_to_open"].iloc[:k].mean())
        nightly = np.array(nightly)
        net = nightly - 2 * COST_PCT
        rows.append({"model": model, "features": features, "nights": len(nightly),
                     "mean_pct": nightly.mean(), "t_stat": nightly.mean() / nightly.std(ddof=1) * np.sqrt(len(nightly)),
                     "hit_rate": (nightly > 0).mean(), "mean_after_cost_pct": net.mean(),
                     "sharpe_after_cost": net.mean() / net.std(ddof=1) * np.sqrt(252)})
    return pd.DataFrame(rows)


def main():
    if MODE == "holdout" and USE_FT:
        raise SystemExit("Fine-tuned scores exist for the walk-forward years and the 2026 test, not for the 2024-2025 holdout")
    if MODE == "final_2026":
        use_final_paths()
    marker = OUT / "DONE"
    if MODE != "dev" and marker.exists():
        raise SystemExit(f"This test was already run ({marker.read_text().strip()}); read the results in {OUT}")
    rows = load_rows("overnight", holdout=HOLDOUT)
    rows = pd.concat([rows, market_features(rows)], axis=1)
    if USE_FT:
        rows[FT] = fine_tuned_scores(rows)
    emb = event_embeddings(rows)
    print(f"{len(rows):,} overnight events, {rows['ticker'].nunique()} stocks; embeddings on {(~np.isnan(emb).any(axis=1)).mean():.1%}", flush=True)
    preds = run_models(rows, emb)
    OUT.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT / "predictions.parquet", index=False)
    metrics, comparisons = score(preds)
    rank = ranking(preds)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    comparisons.to_csv(OUT / "comparisons.csv", index=False)
    rank.to_csv(OUT / "ranking.csv", index=False)
    if MODE != "dev":
        marker.write_text(f"run on {pd.Timestamp.now():%Y-%m-%d %H:%M}, {len(rows):,} events\n")
    pd.set_option("display.width", 220)
    order = list(SETS)
    for task, value in [("direction", "auroc"), ("large", "auroc"), ("size", "mae")]:
        m = metrics[metrics["task"] == task].pivot_table(index="model", columns="features", values=value)[order]
        print(f"\n{task} ({value})\n{m.round(4).to_string()}")
    print("\n" + comparisons[["task", "model", "comparison", "gain_pct", "low", "high", "p_holm", "real"]].round(4).to_string(index=False))
    print("\nranking (long top 20% / short bottom 20% each night, % per night)\n" + rank.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
