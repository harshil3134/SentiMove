"""The final test on 2026: data nobody has looked at while designing the study.

The 2016-2025 files stay as they are. A separate copy of the whole study lives in data/final_2026/:
news and bars for 2016 to now (old files + the 2026 download), and its own events, FinBERT scores and
features, built by exactly the same code. Rebuilding everything (not just 2026) keeps every feature
identical, e.g. "how many earlier events this stock had" counts from 2016 as before.

Steps (run by build_2026.py): `download()` fetches Jan 2026 to yesterday into data/news_2026 and
data/bars_2026; `combine()` joins them with the 2016-2025 files; then the usual events, FinBERT,
features and embeddings stages run with `use_final_paths()`, which points config at that copy.
"""

from __future__ import annotations

import shutil

import pandas as pd

import config
from sentimove.data.alpaca import AlpacaClient, AlpacaError, load_keys

FINAL_DIR = config.DATA_DIR / "final_2026"
FINAL_START = "2026-01-01"                       # test rows: clock start on or after this
NEW_NEWS_DIR = config.DATA_DIR / "news_2026"     # written by download()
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
                raise SystemExit(f"Missing {new}: run the 'download' step of build_2026.py first")
            old = pd.read_parquet(path)
            fresh = pd.read_parquet(new)
            fresh = fresh[fresh[time] >= pd.Timestamp(FINAL_START, tz="UTC")]      # a few 2026 articles carry older dates
            both = pd.concat([old, fresh], ignore_index=True).drop_duplicates(key, keep="first").sort_values(time)
            both.to_parquet(out / path.name, index=False)
        print(f"  {kind}: {len(list(out.glob('*.parquet')))} files -> {out}", flush=True)
    if (config.DATA_DIR / "processed" / "finbert.parquet").exists() and not (FINAL_DIR / "finbert.parquet").exists():
        shutil.copy(config.DATA_DIR / "processed" / "finbert.parquet", FINAL_DIR / "finbert.parquet")   # only new articles get scored


def download() -> pd.DataFrame:
    """News and 5-minute bars from FINAL_START to yesterday, same stocks as the study. Cached and resumable.
    Writes one parquet per ticker to NEW_NEWS_DIR / NEW_BARS_DIR and outputs/download/coverage_2026.csv."""
    end = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%dT23:59:59Z")
    key, secret = load_keys()
    client = AlpacaClient(key, secret, config.ALPACA_DATA_URL, config.CALLS_PER_MINUTE, config.CACHE_DIR)
    tickers = sorted(p.stem for p in (config.DATA_DIR / "news").glob("*.parquet"))
    NEW_NEWS_DIR.mkdir(parents=True, exist_ok=True)
    NEW_BARS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(tickers)} stocks + {config.MARKET_SYMBOL}, {FINAL_START} to {end}", flush=True)
    rows = []
    for i, ticker in enumerate([config.MARKET_SYMBOL, *tickers]):
        row = {"ticker": ticker, "error": ""}
        try:
            bars_path = NEW_BARS_DIR / f"{ticker}.parquet"
            if not bars_path.exists():
                client.bars([ticker], FINAL_START, end, config.BAR_TIMEFRAME, config.BAR_FEED, config.BAR_ADJUSTMENT).to_parquet(bars_path, index=False)
            row["bars"] = len(pd.read_parquet(bars_path, columns=["t"]))
            if ticker != config.MARKET_SYMBOL:              # SPY is only needed for prices
                news_path = NEW_NEWS_DIR / f"{ticker}.parquet"
                if not news_path.exists():
                    client.news([ticker], FINAL_START, end).sort_values("created_at").drop_duplicates("id").to_parquet(news_path, index=False)
                row["articles"] = len(pd.read_parquet(news_path, columns=["id"]))
        except AlpacaError as err:
            row["error"] = str(err)[:200]
        rows.append(row)
        print(f"[{i + 1}/{len(tickers) + 1}] {ticker:6s} bars={row.get('bars', 0):>7,} articles={row.get('articles', 0):>6,} "
              f"calls={client.calls:,} {row['error']}", flush=True)
    out = config.OUTPUT_DIR / "download"
    out.mkdir(parents=True, exist_ok=True)
    coverage = pd.DataFrame(rows)
    coverage.to_csv(out / "coverage_2026.csv", index=False)
    return coverage
