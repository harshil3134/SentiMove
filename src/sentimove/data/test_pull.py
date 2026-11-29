"""Go / no-go check: what does this Alpaca account really return?

Pulls a small sample (a few tickers, one old month and one recent month) and answers:
  1. Does the plan return old news, and do the articles carry a real time of day?
  2. Does the plan return old price bars, from the full-market feed (sip) or only IEX?
  3. How complete are the 5-minute bars (a full trading day has 78)?
The answers are printed and saved to outputs/test_pull/summary.csv.
"""

from __future__ import annotations

import pandas as pd

import config
from sentimove.data.alpaca import AlpacaClient, AlpacaError, load_keys

FULL_DAY_BARS = 78  # 9:30-16:00 in 5-minute steps


def _news_row(client: AlpacaClient, start: str, end: str) -> dict:
    row = {"check": "news", "period": f"{start}..{end}", "feed": ""}
    try:
        news = client.news(config.TEST_TICKERS, start, end)
    except AlpacaError as err:
        return {**row, "ok": False, "detail": str(err)}
    if news.empty:
        return {**row, "ok": False, "detail": "no articles returned"}
    eastern = news["created_at"].dt.tz_convert("America/New_York")
    has_time = (eastern.dt.hour * 60 + eastern.dt.minute + eastern.dt.second).ne(0).mean()
    minutes = eastern.dt.hour * 60 + eastern.dt.minute
    in_hours = ((minutes >= 570) & (minutes < 960) & (eastern.dt.dayofweek < 5)).mean()
    sample = news.sample(min(3, len(news)), random_state=0)
    for _, a in sample.iterrows():
        print(f"    {a['created_at'].tz_convert('America/New_York'):%Y-%m-%d %H:%M:%S ET}  {a['symbols'][:4]}  {a['headline'][:80]}")
    return {**row, "ok": True, "rows": len(news), "detail":
            f"{has_time:.0%} have a time of day; {in_hours:.0%} during trading hours; "
            f"sources: {', '.join(news['source'].value_counts().head(3).index)}"}


def _bars_row(client: AlpacaClient, start: str, end: str, feed: str) -> dict:
    row = {"check": "bars", "period": f"{start}..{end}", "feed": feed}
    try:
        bars = client.bars(config.TEST_TICKERS, start, end, config.BAR_TIMEFRAME, feed, config.BAR_ADJUSTMENT)
    except AlpacaError as err:
        return {**row, "ok": False, "detail": str(err)}
    if bars.empty:
        return {**row, "ok": False, "detail": "no bars returned"}
    eastern = bars["t"].dt.tz_convert("America/New_York")
    minutes = eastern.dt.hour * 60 + eastern.dt.minute
    regular = bars[(minutes >= 570) & (minutes < 960)]
    per_day = regular.groupby(["symbol", eastern[regular.index].dt.date]).size()
    fill = (per_day / FULL_DAY_BARS).groupby("symbol").mean().round(2)
    return {**row, "ok": True, "rows": len(bars),
            "detail": "share of a full day's bars present: " + ", ".join(f"{s} {v:.0%}" for s, v in fill.items())}


def run() -> pd.DataFrame:
    key, secret = load_keys()
    client = AlpacaClient(key, secret, config.ALPACA_DATA_URL, config.CALLS_PER_MINUTE, config.CACHE_DIR / "test_pull")
    rows = []
    for start, end in config.TEST_MONTHS:
        print(f"\nNews {start} to {end}")
        rows.append(_news_row(client, start, end))
        for feed in config.TEST_FEEDS:
            rows.append(_bars_row(client, start, end, feed))
    summary = pd.DataFrame(rows)
    out = config.OUTPUT_DIR / "test_pull"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    print()
    for r in rows:
        print(f"[{'OK ' if r['ok'] else 'FAIL'}] {r['check']:4s} {r['feed']:3s} {r['period']}  rows={r.get('rows', 0):>7}  {r['detail']}")
    print(f"\n{client.calls} API calls. Saved {out / 'summary.csv'}")
    return summary
