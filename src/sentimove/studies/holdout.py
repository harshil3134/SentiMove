"""The one-time final test on the holdout years.

Every model is trained once on all development years, with the same features, settings grid and
tuning rule as before (tuning still uses only the most recent slice of the training rows), and
then scored on the holdout, which nothing has looked at until now. The point is to check that the
development results were not the product of choices made while looking at those years.

This stage refuses to run a second time: a holdout that has been used to make decisions is no
longer a fair test.
"""

from __future__ import annotations

import pandas as pd

import config
from sentimove.evaluation.compare import compare_all
from sentimove.studies.train import STUDIES, summary_table, train_and_score


def run() -> pd.DataFrame:
    study = config.STUDY
    out = config.OUTPUT_DIR / ("holdout" if study == "intraday" else f"holdout_{study}")
    marker = out / "DONE"
    if marker.exists():
        raise SystemExit(f"The holdout was already run ({marker.read_text().strip()}). Results are in {out}. "
                         "It is not run twice: read the saved results instead.")
    out.mkdir(parents=True, exist_ok=True)
    predictions = train_and_score(out, test_years=None, study=study)
    comparisons = compare_all(predictions, config.BOOTSTRAP_SAMPLES, config.SEED)
    comparisons.to_csv(out / "comparisons.csv", index=False)

    # Side by side with the development results.
    dev = summary_table(pd.read_csv(config.OUTPUT_DIR / STUDIES[study]["out"] / "metrics.csv"))
    hold = summary_table(pd.read_csv(out / "metrics.csv"))
    side = dev.join(hold, lsuffix="_dev", rsuffix="_holdout")
    side.to_csv(out / "dev_vs_holdout.csv")
    marker.write_text(f"run on {pd.Timestamp.now():%Y-%m-%d %H:%M}, {predictions['row'].nunique():,} holdout events\n")
    print("\nDevelopment (2020-2023 walk-forward) next to holdout:")
    print(side.to_string())
    show = comparisons[["task", "model", "comparison", "gain_pct", "p_holm", "real"]].round({"gain_pct": 2, "p_holm": 4})
    print("\nHoldout comparisons (gain_pct = error removed, in % of the reference's error):")
    print(show.to_string(index=False))
    return predictions
