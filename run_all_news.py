"""Study 4, the all-news design: every prediction reads every relevant article known at that moment.
Run with `python run_all_news.py` (after build_data.py and build_2026.py).

Steps:
  score     FinBERT scores + embeddings for relevant articles that never had them (PyTorch, own process)
  articles  the relevant-article table (features/articles.py)
  build     the overnight 9:00 snapshot table and the intraday table (studies/all_news.py)
  run       models for MODE: "dev" (walk-forward 2020-2023), "holdout" (2024-2025), "final_2026" (2026);
            holdout and 2026 run once each
Results: outputs/all_news_<MODE>/ (metrics.csv, comparisons.csv, ranking.csv).
"""

import multiprocessing
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

from sentimove.data.final_2026 import use_final_paths  # noqa: E402
from sentimove.features import articles  # noqa: E402
from sentimove.studies import all_news  # noqa: E402

# ------------------------------------------------------------------ settings
STEPS = ["run"]                     # full rebuild: ["score", "articles", "build", "run"]
MODE = "dev"


def score_step() -> None:
    use_final_paths()
    articles.score_missing()


if __name__ == "__main__":
    for step in STEPS:
        print(f"=== {step} ===", flush=True)
        if step == "score":
            worker = multiprocessing.get_context("spawn").Process(target=score_step)     # PyTorch apart from LightGBM
            worker.start()
            worker.join()
        elif step == "articles":
            use_final_paths()
            articles.build()
        elif step == "build":
            all_news.build()
        elif step == "run":
            all_news.run(MODE)
