"""Hyperparameter search and LightGBM input changes for study 4's overnight designs (studies/tuning.py).
Run with `python run_tuning.py` (after run_all_news.py has built the study 4 tables).

Development years only: walk-forward 2020-2023. The holdout and 2026 test are not touched.

Steps:
  search   current settings vs an Optuna search, per fold, for every model; LightGBM also tries input
           changes. Resumable: one forecast file per design and model in outputs/tuning/parts/
  report   scores, the bootstrap comparisons and outputs/tuning/tuning.md (report/tuning.py)
"""

import multiprocessing
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

from sentimove.studies import tuning  # noqa: E402

# ------------------------------------------------------------------ settings
STEPS = ["search", "report"]
MODELS = ["lightgbm", "ridge", "elastic_net", "random_forest", "mlp"]      # GRU needs a price path study 4 lacks
NEURAL = ["mlp"]

if __name__ == "__main__":
    for step in STEPS:
        print(f"=== {step} ===", flush=True)
        if step == "search":
            # PyTorch and LightGBM cannot share a process on a Mac (models/__init__.py): one process per group.
            for group in ([m for m in MODELS if m not in NEURAL], [m for m in MODELS if m in NEURAL]):
                if not group:
                    continue
                worker = multiprocessing.get_context("spawn").Process(target=tuning.run_group, args=(group,))
                worker.start()
                worker.join()
                if worker.exitcode != 0:
                    raise SystemExit(f"Search for {group} failed (exit code {worker.exitcode})")
        elif step == "report":
            from sentimove.report import tuning as tuning_report
            print(tuning_report.write(), flush=True)
