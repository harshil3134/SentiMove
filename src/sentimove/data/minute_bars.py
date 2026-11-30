"""1-minute bars for the study's stocks and SPY, 2016 to Nov 2026, from Alpaca (same feed and split
adjustment as the 5-minute bars).

Why: price activity peaks in the 10 minutes around both Benzinga articles and SEC filings, and 5-minute
bars cannot show which comes first. 1-minute bars can.

Resumable: each (ticker, year) is saved as it arrives in data/bars_1min/parts/; `combine()` joins them into
data/bars_1min/<ticker>.parquet and removes the parts. Alpaca's request cache is not used (the disk would
hold the bars twice).
"""

from __future__ import annotations

import shutil
import time

import pandas as pd

import config
from sentimove.data.alpaca import AlpacaClient, AlpacaError, load_keys
from sentimove.data.download import year_chunks

MINUTE_DIR = config.DATA_DIR / "bars_1min"
END = "2026-11-14"                                 # same end as the 2026 copy of the data


def download() -> None:
    key, secret = load_keys()
    client = AlpacaClient(key, secret, config.ALPACA_DATA_URL, config.CALLS_PER_MINUTE, cache_dir=None)
    tickers = [config.MARKET_SYMBOL, *sorted(p.stem for p in (config.DATA_DIR / "news").glob("*.parquet"))]
    parts = MINUTE_DIR / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    began = time.time()
    for i, ticker in enumerate(tickers):
        if (MINUTE_DIR / f"{ticker}.parquet").exists():
            continue
        for lo, hi in year_chunks(config.STUDY_START, END):
            path = parts / f"{ticker}_{lo[:4]}.parquet"
            if path.exists():
                continue
            try:
                client.bars([ticker], lo, hi, "1Min", config.BAR_FEED, config.BAR_ADJUSTMENT).to_parquet(path, index=False)
            except AlpacaError as err:
                print(f"  {ticker} {lo[:4]}: {err}", flush=True)
        minutes = (time.time() - began) / 60
        print(f"[{i + 1}/{len(tickers)}] {ticker} done, {client.calls:,} calls, {minutes:.0f} min", flush=True)


def combine() -> None:
    """One file per ticker from its yearly parts; the parts are removed once the file is written."""
    parts = MINUTE_DIR / "parts"
    for ticker in sorted({p.stem.rsplit("_", 1)[0] for p in parts.glob("*.parquet")}):
        files = sorted(parts.glob(f"{ticker}_*.parquet"))
        bars = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates("t").sort_values("t")
        bars.to_parquet(MINUTE_DIR / f"{ticker}.parquet", index=False)
        for f in files:
            f.unlink()
    if parts.exists() and not any(parts.iterdir()):
        shutil.rmtree(parts)
    print(f"  {len(list(MINUTE_DIR.glob('*.parquet')))} tickers in {MINUTE_DIR}", flush=True)
