"""Build the 2026 final-test data: combine old + 2026 files, then events, FinBERT scores, features and
FinBERT embeddings, all with the study's own code. Run with `python scripts/build_2026.py`.

Run scripts/download_2026.py first. Everything goes to data/final_2026/ (see sentimove/final_2026.py);
the 2016-2025 files are not touched. Nothing here looks at 2026 results: it only builds the inputs.
Uses PyTorch (FinBERT), so it runs in its own process, before any LightGBM script.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd

import config
from sentimove.events import build as events
from sentimove.features import build as features, finbert
from sentimove.data.final_2026 import FINAL_START, combine, use_final_paths

# ------------------------------------------------------------------ settings
STEPS = ["combine", "events", "finbert", "features", "embed"]      # drop steps already done to rerun only the rest


def main():
    use_final_paths()
    if "combine" in STEPS:
        print("=== combine ===", flush=True)
        combine()
    if "events" in STEPS:
        print("=== events ===", flush=True)
        events.run()
    if "finbert" in STEPS:
        print("=== finbert ===", flush=True)
        finbert.run()
    if "features" in STEPS:
        print("=== features ===", flush=True)
        features.run()
    if "embed" in STEPS:
        print("=== embed (FinBERT) ===", flush=True)
        import embed_headlines
        embed_headlines.MODEL = "finbert"
        embed_headlines.main()
    table = pd.read_parquet(config.FEATURES_PATH, columns=["clock_start", "is_control", "session"])
    new = table[(table["clock_start"] >= pd.Timestamp(FINAL_START, tz="UTC")) & ~table["is_control"]]
    print(f"\n2026 news events: {len(new):,} ({new['session'].isin(['pre', 'after']).sum():,} outside trading hours)")


if __name__ == "__main__":
    main()
