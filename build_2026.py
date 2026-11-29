"""Build the data for the one-time 2026 test. Run with `python build_2026.py` (after build_data.py).

Downloads Jan 2026 to yesterday, joins it with the 2016-2025 files in data/final_2026/, then runs the
same events, FinBERT, features and embeddings code as build_data.py on that copy. The 2016-2025 files
are not touched. Code: src/sentimove/data/final_2026.py.
Uses PyTorch (FinBERT), so it runs in its own process, never alongside a LightGBM run.
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

import pandas as pd  # noqa: E402

import config  # noqa: E402
from sentimove.data import final_2026  # noqa: E402
from sentimove.events import build as events  # noqa: E402
from sentimove.features import build as features, embeddings, finbert  # noqa: E402

# ------------------------------------------------------------------ settings
STEPS = ["download", "combine", "events", "finbert", "features", "embed"]   # drop steps already done

if __name__ == "__main__":
    if "download" in STEPS:
        print("=== download ===", flush=True)
        final_2026.download()
    final_2026.use_final_paths()
    for name, step in [("combine", final_2026.combine), ("events", events.run), ("finbert", finbert.run),
                       ("features", features.run), ("embed", embeddings.run)]:
        if name in STEPS:
            print(f"=== {name} ===", flush=True)
            step()
    table = pd.read_parquet(config.FEATURES_PATH, columns=["clock_start", "is_control", "session"])
    new = table[(table["clock_start"] >= pd.Timestamp(final_2026.FINAL_START, tz="UTC")) & ~table["is_control"]]
    print(f"\n2026 news events: {len(new):,} ({new['session'].isin(['pre', 'after']).sum():,} outside trading hours)")
