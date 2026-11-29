"""Full download: news and 5-minute bars for every study ticker plus the market symbol.

Requests are made one ticker and one year at a time and cached, so an interrupted run picks up
where it stopped. The result is one parquet per ticker in data/news and data/bars, plus
outputs/download/coverage.csv showing how much each ticker has in each year.
"""

from __future__ import annotations

import pandas as pd

import config
from sentimove.data.alpaca import AlpacaClient, AlpacaError, load_keys
from sentimove.data.universe import pick_tickers


def year_chunks(start: str, end: str) -> list[tuple[str, str]]:
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    for year in range(first.year, last.year + 1):
        lo, hi = max(first, pd.Timestamp(year, 1, 1)), min(last, pd.Timestamp(year, 12, 31))
        chunks.append((f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}T23:59:59Z"))
    return chunks


def _one_ticker(client: AlpacaClient, ticker: str, chunks, want_news: bool) -> dict:
    row = {"ticker": ticker, "error": ""}
    try:
        bars_path = config.BARS_DIR / f"{ticker}.parquet"
        if not bars_path.exists():
            bars = pd.concat([client.bars([ticker], lo, hi, config.BAR_TIMEFRAME, config.BAR_FEED, config.BAR_ADJUSTMENT)
                              for lo, hi in chunks], ignore_index=True)
            bars_path.parent.mkdir(parents=True, exist_ok=True)
            bars.to_parquet(bars_path, index=False)
        bars = pd.read_parquet(bars_path, columns=["t"])
        row["bars"] = len(bars)
        for year, n in bars["t"].dt.year.value_counts().items():
            row[f"bar_days_{year}"] = round(n / 78)  # rough: regular session has 78 five-minute bars
        if want_news:
            news_path = config.NEWS_DIR / f"{ticker}.parquet"
            if not news_path.exists():
                names = [ticker, *config.FORMER_SYMBOLS.get(ticker, [])]
                news = pd.concat([client.news([name], lo, hi) for name in names for lo, hi in chunks], ignore_index=True)
                news = news.sort_values("created_at")
                news_path.parent.mkdir(parents=True, exist_ok=True)
                news.drop_duplicates("id").to_parquet(news_path, index=False)
            news = pd.read_parquet(news_path, columns=["created_at"])
            row["articles"] = len(news)
            for year, n in news["created_at"].dt.year.value_counts().items():
                row[f"news_{year}"] = n
    except AlpacaError as err:
        row["error"] = str(err)[:200]
    return row


def run() -> pd.DataFrame:
    key, secret = load_keys()
    client = AlpacaClient(key, secret, config.ALPACA_DATA_URL, config.CALLS_PER_MINUTE, config.CACHE_DIR)
    tickers = pick_tickers(config.UNIVERSE_RANKING, config.N_TICKERS, config.INCLUDE_TICKERS, config.EXCLUDE_TICKERS)
    chunks = year_chunks(config.STUDY_START, config.STUDY_END)
    rows = []
    for i, ticker in enumerate([config.MARKET_SYMBOL, *tickers]):
        # The market symbol is only needed for prices; its news is market-wide, not about one company.
        row = _one_ticker(client, ticker, chunks, want_news=ticker != config.MARKET_SYMBOL)
        rows.append(row)
        print(f"[{i + 1}/{len(tickers) + 1}] {ticker:6s} bars={row.get('bars', 0):>8,} articles={row.get('articles', 0):>7,} "
              f"calls so far={client.calls:,} {row['error']}", flush=True)
    coverage = pd.DataFrame(rows).fillna(0)
    coverage = coverage[["ticker", "error", *sorted(c for c in coverage if c not in ("ticker", "error"))]]
    out = config.OUTPUT_DIR / "download"
    out.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(out / "coverage.csv", index=False)
    print(f"\nDone: {len(rows)} tickers, {client.calls:,} API calls. Coverage table: {out / 'coverage.csv'}")
    return coverage
