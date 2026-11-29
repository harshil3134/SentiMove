"""Build all the data the three studies use. Run with `python build_data.py`.

Steps, in order (each is resumable or cached, so a rerun skips what is done):
  test_pull  check what the Alpaca account returns before the big download   (data/universe, data/test_pull)
  download   news and 5-minute bars, 100 stocks + SPY, 2016-2025              (data/download.py)
  events     articles -> news events, plus quiet control times, and targets  (events/build.py, events/targets.py)
  finbert    FinBERT sentiment of every headline and summary                (features/finbert.py)
  features   everything known at publication time, per event               (features/build.py)
  embed      FinBERT embeddings of every headline (used by study 3)         (features/embeddings.py)
Needs ALPACA_KEY and ALPACA_SECRET in .env for the first two steps.
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

from sentimove.data import download, test_pull  # noqa: E402
from sentimove.events import build as events  # noqa: E402
from sentimove.features import build as features, embeddings, finbert  # noqa: E402

# ------------------------------------------------------------------ settings
STEPS = ["test_pull", "download", "events", "finbert", "features", "embed"]

FUNCTIONS = {"test_pull": test_pull.run, "download": download.run, "events": events.run,
             "finbert": finbert.run, "features": features.run, "embed": embeddings.run}

if __name__ == "__main__":
    for step in STEPS:
        print(f"=== {step} ===", flush=True)
        FUNCTIONS[step]()
