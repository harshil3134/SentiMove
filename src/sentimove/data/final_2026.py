"""The final test on 2026: data nobody has looked at while designing the study.

The 2016-2025 files stay as they are. A separate copy of the whole study lives in data/final_2026/:
news and bars for 2016 to now (old files + the 2026 download), and its own events, FinBERT scores and
features, built by exactly the same code. Rebuilding everything (not just 2026) keeps every feature
identical, e.g. "how many earlier events this stock had" counts from 2016 as before.

`use_final_paths()` points config at that copy; every stage then reads and writes there.
"""

from __future__ import annotations

import shutil

import pandas as pd

import config

FINAL_DIR = config.DATA_DIR / "final_2026"
FINAL_START = "2026-01-01"                       # test rows: clock start on or after this
NEW_NEWS_DIR = config.DATA_DIR / "news_2026"     # written by scripts/download_2026.py
NEW_BARS_DIR = config.DATA_DIR / "bars_2026"


def use_final_paths() -> None:
    """Point config at the final copy. HOLDOUT_START becomes the 2026 cut, so the holdout split
    (train before, test from) is the 2026 test; 2024-2025 are ordinary training years here."""
    config.NEWS_DIR = FINAL_DIR / "news"
    config.BARS_DIR = FINAL_DIR / "bars"
    config.EVENTS_PATH = FINAL_DIR / "events.parquet"
    config.FEATURES_PATH = FINAL_DIR / "features.parquet"
    config.FINBERT_PATH = FINAL_DIR / "finbert.parquet"
    config.HOLDOUT_START = FINAL_START
    config.STUDY_END = pd.Timestamp.now().strftime("%Y-%m-%d")


def combine() -> None:
    """Old + 2026 news and bars, one file per ticker, in data/final_2026/. Safe to rerun."""
    old_news, old_bars = config.DATA_DIR / "news", config.DATA_DIR / "bars"
    for kind, old_dir, new_dir, key, time in [("news", old_news, NEW_NEWS_DIR, "id", "created_at"),
                                             ("bars", old_bars, NEW_BARS_DIR, "t", "t")]:
        out = FINAL_DIR / kind
        out.mkdir(parents=True, exist_ok=True)
        for path in sorted(old_dir.glob("*.parquet")):
            new = new_dir / path.name
            if not new.exists():
                raise SystemExit(f"Missing {new}: run scripts/download_2026.py first")
            old = pd.read_parquet(path)
            fresh = pd.read_parquet(new)
            fresh = fresh[fresh[time] >= pd.Timestamp(FINAL_START, tz="UTC")]      # a few 2026 articles carry older dates
            both = pd.concat([old, fresh], ignore_index=True).drop_duplicates(key, keep="first").sort_values(time)
            both.to_parquet(out / path.name, index=False)
        print(f"  {kind}: {len(list(out.glob('*.parquet')))} files -> {out}", flush=True)
    if (config.DATA_DIR / "processed" / "finbert.parquet").exists() and not (FINAL_DIR / "finbert.parquet").exists():
        shutil.copy(config.DATA_DIR / "processed" / "finbert.parquet", FINAL_DIR / "finbert.parquet")   # only new articles get scored
