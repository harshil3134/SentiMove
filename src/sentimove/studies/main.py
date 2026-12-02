"""The three main studies. Every one reads every relevant article known at the moment of prediction, with
its FinBERT embedding (studies/all_news.py builds the tables):

  study 1  intraday  each news burst during trading hours + the day's earlier news -> the next 60 minutes
  study 2  forecast  all news since the close, prices up to 9:00 a.m. -> the move from 9:00 to the open
  study 3  explain   all news since the close, prices up to the close -> the move from the close to the open
                     (not a forecast: it measures how much of the overnight move the news accounts for)

Five models (ridge, elastic net, LightGBM, random forest, MLP) x three feature sets (price; price + news
scores; price + news scores + embeddings) x three tasks (direction, large move, size). The GRU of the
earlier first-article design needs the bars before each prediction, which these tables do not hold.

Periods: "dev" = walk-forward 2020-2023; "holdout" = train before 2024, test 2024-2025; "final_2026" = train
before 2026, test 2026. Holdout and 2026 had already been used once (ridge and LightGBM, study 4 of the
first report), so they are reruns of periods already seen; each still runs only once here (DONE marker).

Outputs: outputs/studies_<mode>/ predictions.parquet, metrics.csv, comparisons.csv (+ parts/).
"""

from __future__ import annotations

import pandas as pd

import config
from sentimove.studies.all_news import COMPARE, run_design
from sentimove.studies.news_value import score

STUDIES = {"intraday": "Study 1: intraday", "forecast": "Study 2: overnight forecast", "explain": "Study 3: overnight explain"}
MODELS = ["ridge", "elastic_net", "lightgbm", "random_forest", "mlp"]
NEURAL = ["mlp"]


def out_dir(mode: str):
    return config.OUTPUT_DIR / f"studies_{mode}"


def run_group(mode: str, models: list[str]) -> None:
    """Forecasts of these models for every study; one file per study and model (resumable)."""
    parts = out_dir(mode) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for design in STUDIES:
        for name in models:
            path = parts / f"{design}_{name}.parquet"
            if path.exists():
                continue
            run_design(design, "excess", mode, [name]).assign(design=design).to_parquet(path, index=False)


def gather(mode: str) -> pd.DataFrame:
    """All forecasts of one period, scored per study (and, for study 1, on clean rows: no other news in the hour)."""
    out = out_dir(mode)
    preds = pd.concat([pd.read_parquet(f) for f in sorted((out / "parts").glob("*.parquet"))], ignore_index=True)
    preds.to_parquet(out / "predictions.parquet", index=False)
    metrics, comparisons = [], []
    for design, part in preds.groupby("design"):
        groups = [("all", part)] + ([("clean", part[part["clean"].astype(bool)])] if design == "intraday" else [])
        for subset, p in groups:
            m, c = score(p, COMPARE)
            metrics.append(m.assign(design=design, rows=subset))
            comparisons.append(c.assign(design=design, rows=subset))
    pd.concat(metrics).to_csv(out / "metrics.csv", index=False)
    pd.concat(comparisons).to_csv(out / "comparisons.csv", index=False)
    if mode != "dev":
        (out / "DONE").write_text(f"run on {pd.Timestamp.now():%Y-%m-%d %H:%M}\n")
    return preds
