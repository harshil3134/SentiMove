"""The three main studies, all reading every relevant article known at prediction time (studies/main.py).
Run with `python run_studies.py` after run_all_news.py has built the article tables.

Settings below: MODES to run. "dev" = walk-forward 2020-2023; "holdout" = 2024-2025; "final_2026" = 2026.
Holdout and 2026 run once each (a DONE marker in outputs/studies_<mode>/).
"""

import multiprocessing
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

from sentimove.studies import main  # noqa: E402

# ------------------------------------------------------------------ settings
MODES = ["dev", "holdout", "final_2026"]

if __name__ == "__main__":
    for mode in MODES:
        if mode != "dev" and (main.out_dir(mode) / "DONE").exists():
            print(f"{mode}: already run, see {main.out_dir(mode)}")
            continue
        print(f"=== {mode} ===", flush=True)
        # PyTorch and LightGBM cannot share a process on a Mac (models/__init__.py): one process per group.
        for group in ([m for m in main.MODELS if m not in main.NEURAL], main.NEURAL):
            worker = multiprocessing.get_context("spawn").Process(target=main.run_group, args=(mode, group))
            worker.start()
            worker.join()
            if worker.exitcode != 0:
                raise SystemExit(f"{mode} {group} failed (exit code {worker.exitcode})")
        main.gather(mode)
        print(f"  -> {main.out_dir(mode)}", flush=True)
