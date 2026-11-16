"""Do LLM headline scores add anything? Retrain on the stocks scored by scripts/llm_score.py, with and
without the LLM features, using the same walk-forward years (2020-2023), tuning rule and scoring as the
main study. Run with `python scripts/llm_experiment.py`; settings below.

Feature sets compared, per study:
  base           = what the main study uses (intraday: context + content + reaction; overnight: context + content at P)
  base + llm     = base plus the LLM features             -> do LLM scores add to the word scorers and FinBERT?
  no-content+llm = base with the content block swapped for the LLM features -> can they replace them?
Output: outputs/llm_experiment/<study>_metrics.csv, <study>_comparisons.csv, printed tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import pandas as pd

import config
from llm_score import TICKERS
from sentimove.compare import day_block_bootstrap, holm, row_loss
from sentimove.evaluate import direction_scores
from sentimove.features import CONTEXT, REACTION
from sentimove.llm_features import LLM_COLUMNS, event_features
from sentimove.models import load
from sentimove.models.base import TASKS, predict
from sentimove.train import STUDIES, fit_best, load_rows, split_plan

# ------------------------------------------------------------------ settings
STUDIES_TO_RUN = ["intraday", "overnight"]
MODELS = ["ridge", "lightgbm"]                      # fast, one linear and one tree model
OUT = config.OUTPUT_DIR / "llm_experiment"


def feature_sets(study: str) -> dict[str, list[str]]:
    content = STUDIES[study]["content"]
    rest = CONTEXT + (REACTION if study == "intraday" else [])
    return {"base": rest + content, "base+llm": rest + content + LLM_COLUMNS, "no-content+llm": rest + LLM_COLUMNS}


def run_study(study: str) -> None:
    rows = load_rows(study, TICKERS)
    rows = pd.concat([rows, event_features(rows, at_publication=(study == "overnight"))], axis=1)
    print(f"\n=== {study}: {len(rows):,} events, LLM features present on {rows[LLM_COLUMNS[0]].notna().mean():.1%}")
    sets = feature_sets(study)
    preds = []
    for name in MODELS:
        module = load(name)
        for year, train_idx, test_idx in split_plan(rows, config.TEST_YEARS):
            train, test = rows.loc[train_idx], rows.loc[test_idx]
            for set_name, columns in sets.items():
                for task in TASKS:
                    model, _ = fit_best(module, task, train, columns, config.TUNE_FRACTION, config.SEED)
                    preds.append(test[["row", "clock_start", "direction", "magnitude"]].assign(
                        year=year, task=task, model=name, features=set_name, predicted=predict(model, task, test[columns])))
            print(f"  {name} {year} done (train={len(train):,}, test={len(test):,})", flush=True)
    preds = pd.concat(preds, ignore_index=True)

    metrics = []
    for (task, model, features), part in preds.groupby(["task", "model", "features"]):
        if task == "direction":
            metrics.append({"task": task, "model": model, "features": features,
                            **direction_scores(part["direction"].to_numpy(), part["predicted"].to_numpy())})
        else:
            metrics.append({"task": task, "model": model, "features": features,
                            "mae": float(np.abs(part["magnitude"] - part["predicted"]).mean())})
    metrics = pd.DataFrame(metrics)

    comparisons = []
    for (task, model), part in preds.groupby(["task", "model"]):
        losses = {f: pd.Series(row_loss(task, p), index=p["row"].to_numpy()).sort_index() for f, p in part.groupby("features")}
        days = part.drop_duplicates("row").set_index("row").sort_index()["clock_start"].dt.normalize().to_numpy()
        for label, new, old in [("llm added to base", "base+llm", "base"), ("llm instead of content", "no-content+llm", "base")]:
            result = day_block_bootstrap((losses[old] - losses[new]).to_numpy(), days, config.BOOTSTRAP_SAMPLES, config.SEED)
            comparisons.append({"task": task, "model": model, "comparison": label,
                                "gain_pct": 100 * result["gain"] / losses[old].mean(), **result})
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_holm"] = comparisons.groupby("task")["p"].transform(lambda p: holm(p.to_numpy()))
    comparisons["real"] = (comparisons["p_holm"] < 0.05) & (comparisons["gain"] > 0)

    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / f"{study}_metrics.csv", index=False)
    comparisons.to_csv(OUT / f"{study}_comparisons.csv", index=False)
    print(metrics.pivot_table(index=["task", "model"], columns="features", values=["auroc", "mae"]).round(4).dropna(axis=1, how="all").to_string())
    print(comparisons[["task", "model", "comparison", "gain_pct", "p_holm", "real"]].round({"gain_pct": 2, "p_holm": 4}).to_string(index=False))


def main():
    for study in STUDIES_TO_RUN:
        run_study(study)


if __name__ == "__main__":
    main()
