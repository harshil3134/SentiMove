"""Download 2026 news and 5-minute bars for the study's stocks: a fresh test period nobody has looked at.
Run with `python scripts/download_2026.py`. Resumable (every request is cached in data/alpaca).

Kept apart from the 2016-2025 files (data/news_2026, data/bars_2026) so nothing already built changes.
Output: one parquet per ticker in each folder, plus outputs/download/coverage_2026.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import pandas as pd

import config
from sentimove.data.alpaca import AlpacaClient, AlpacaError, load_keys

# ------------------------------------------------------------------ settings
START = "2026-01-01"
END = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%dT23:59:59Z")   # through yesterday
NEWS_OUT = config.DATA_DIR / "news_2026"
BARS_OUT = config.DATA_DIR / "bars_2026"


def main():
    key, secret = load_keys()
    client = AlpacaClient(key, secret, config.ALPACA_DATA_URL, config.CALLS_PER_MINUTE, config.CACHE_DIR)
    tickers = sorted(p.stem for p in config.NEWS_DIR.glob("*.parquet"))          # same stocks as the study
    NEWS_OUT.mkdir(parents=True, exist_ok=True)
    BARS_OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(tickers)} stocks + {config.MARKET_SYMBOL}, {START} to {END}", flush=True)
    rows = []
    for i, ticker in enumerate([config.MARKET_SYMBOL, *tickers]):
        row = {"ticker": ticker, "error": ""}
        try:
            bars_path = BARS_OUT / f"{ticker}.parquet"
            if not bars_path.exists():
                client.bars([ticker], START, END, config.BAR_TIMEFRAME, config.BAR_FEED, config.BAR_ADJUSTMENT).to_parquet(bars_path, index=False)
            row["bars"] = len(pd.read_parquet(bars_path, columns=["t"]))
            if ticker != config.MARKET_SYMBOL:
                news_path = NEWS_OUT / f"{ticker}.parquet"
                if not news_path.exists():
                    news = client.news([ticker], START, END).sort_values("created_at").drop_duplicates("id")
                    news.to_parquet(news_path, index=False)
                row["articles"] = len(pd.read_parquet(news_path, columns=["id"]))
        except AlpacaError as err:
            row["error"] = str(err)[:200]
        rows.append(row)
        print(f"[{i + 1}/{len(tickers) + 1}] {ticker:6s} bars={row.get('bars', 0):>7,} articles={row.get('articles', 0):>6,} "
              f"calls={client.calls:,} {row['error']}", flush=True)
    out = config.OUTPUT_DIR / "download"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "coverage_2026.csv", index=False)
    print(f"Done: {client.calls:,} API calls. Coverage: {out / 'coverage_2026.csv'}", flush=True)


if __name__ == "__main__":
    main()
