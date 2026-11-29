"""Study 1: how a stock moves in the 60 minutes after news (all news, clock start at the next
5-minute bar during trading hours, or at the next open).
Run with `python run_intraday.py` (after build_data.py).

Steps:
  train    six models (ridge, elastic net, LightGBM, random forest, MLP, GRU), walk-forward 2020-2023,
           each on several feature sets                                   -> outputs/models/
  compare  is each gain real? (day-block bootstrap + Holm correction)     -> outputs/models/comparisons.csv
  holdout  one-time test on 2024-2025; ALREADY RUN, refuses to run again -> outputs/holdout/
  report   tables and charts for studies 1 and 2                         -> outputs/report/
Code: src/sentimove/studies/train.py, holdout.py; evaluation/compare.py; report/. Model settings: config.py.
Already-trained models are kept (see RETRAIN_ALL in config.py), so a rerun only gathers and scores.
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

from sentimove.evaluation import compare  # noqa: E402
from sentimove.report import build as report  # noqa: E402
from sentimove.studies import holdout, train  # noqa: E402

# ------------------------------------------------------------------ settings
STUDY = "intraday"
STEPS = ["train", "compare", "report"]          # add "holdout" only for a first, one-time run

if __name__ == "__main__":
    for step in STEPS:
        print(f"=== {step} ===", flush=True)
        {"train": lambda: train.run(STUDY), "compare": lambda: compare.run(STUDY),
         "holdout": lambda: holdout.run(STUDY), "report": report.run}[step]()
