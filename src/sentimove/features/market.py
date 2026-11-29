"""Daily market features the event table lacked: momentum, RSI, moving averages, range, distance from the
yearly high, the stock's usual overnight gap, earnings timing, and how much this stock usually moves on
overnight news. Everything uses only what is known at publication P: daily bars of sessions that had
closed by P, and earlier events whose target had been realised by P.

Earnings dates come from the news itself (days with an earnings-results headline). Companies announce
these dates weeks ahead, so treating them as a known calendar is standard; the results themselves are
not used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from sentimove.features.build import published_at
from sentimove.data.calendar import ET, build_calendar, to_ns
from sentimove.events.targets import regular_bars

MARKET = ["d_ret_5", "d_ret_20", "d_ret_60", "rsi_14", "ma20_gap", "ma50_gap", "atr_14", "high_52w_gap",
          "gap_20d", "earnings_soon", "days_since_earnings", "usual_reaction", "n_past_events"]
RESULTS = (r"\bQ[1-4]\b.{0,40}\b(?:EPS|Earnings|Results|Revenue|Sales)\b|\bEPS\b.{0,40}\b(?:Beat|Miss|Est|Estimate)"
           r"|\b(?:Reports?|Posts?)\b.{0,30}\b(?:Quarter|Q[1-4]|Fiscal)\b")


def daily_bars(ticker: str, calendar: pd.DataFrame) -> pd.DataFrame:
    """Open, high, low, close of each regular session (row i = calendar day i)."""
    bars = regular_bars(pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet"), calendar)
    day = np.searchsorted(to_ns(calendar["open"]), to_ns(bars["t"]), side="right") - 1
    return bars.assign(day=day).groupby("day").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reindex(range(len(calendar)))


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    change = close.diff()
    up = change.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def daily_table(d: pd.DataFrame) -> pd.DataFrame:
    """Features of each session, known at its close."""
    c = d["c"].ffill()
    prev = c.shift()
    true_range = pd.concat([d["h"] - d["l"], (d["h"] - prev).abs(), (d["l"] - prev).abs()], axis=1).max(axis=1)
    return pd.DataFrame({
        "d_ret_5": 100 * np.log(c / c.shift(5)), "d_ret_20": 100 * np.log(c / c.shift(20)), "d_ret_60": 100 * np.log(c / c.shift(60)),
        "rsi_14": _rsi(c), "ma20_gap": 100 * (c / c.rolling(20).mean() - 1), "ma50_gap": 100 * (c / c.rolling(50).mean() - 1),
        "atr_14": 100 * true_range.rolling(14).mean() / c, "high_52w_gap": 100 * (c / c.rolling(252, min_periods=60).max() - 1),
        "gap_20d": 100 * (d["o"] / prev - 1).abs().rolling(20, min_periods=10).mean(),
    })


def earnings_days(ticker: str, calendar: pd.DataFrame) -> np.ndarray:
    """Calendar indexes of the trading days on which results came out (after-hours results count for the next day)."""
    news = pd.read_parquet(config.NEWS_DIR / f"{ticker}.parquet", columns=["created_at", "headline"])
    hits = news[news["headline"].str.contains(RESULTS, case=False, regex=True, na=False)]
    k = np.searchsorted(to_ns(calendar["close"]), to_ns(hits["created_at"]), side="left")   # first close at/after the headline
    return np.unique(k[k < len(calendar)])


def market_features(rows: pd.DataFrame) -> pd.DataFrame:
    """MARKET columns for each row of `rows` (same order)."""
    spy = pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet")
    calendar = build_calendar(spy)
    closes, opens = to_ns(calendar["close"]), to_ns(calendar["open"])
    p = published_at(rows)
    out = pd.DataFrame(np.nan, index=rows.index, columns=MARKET)
    for ticker, idx in rows.groupby("ticker").groups.items():
        part = rows.loc[idx]
        table = daily_table(daily_bars(ticker, calendar))
        last = np.searchsorted(closes, p[rows.index.get_indexer(idx)], side="right") - 1    # last session closed by P
        ok = last >= 0
        values = table.to_numpy()[np.clip(last, 0, None)]
        values[~ok] = np.nan
        out.loc[idx, table.columns] = values
        # earnings: results due between P and the clock start (tonight / tomorrow morning), and days since the last one
        target_day = np.searchsorted(opens, to_ns(part["clock_start"]), side="right") - 1
        days = earnings_days(ticker, calendar)
        nxt = np.searchsorted(days, last + 1, side="left")
        out.loc[idx, "earnings_soon"] = ((nxt < len(days)) & (days[np.clip(nxt, 0, len(days) - 1)] <= target_day)).astype(float)
        before = np.searchsorted(days, last, side="right") - 1
        since = np.where(before >= 0, last - days[np.clip(before, 0, None)], np.nan)
        out.loc[idx, "days_since_earnings"] = np.minimum(since, 120)
    # the stock's usual overnight move on news: average size of its earlier events whose next open came before P
    order = rows.assign(_p=p).sort_values("clock_start")
    done = order[["ticker", "clock_start", "magnitude"]].copy()
    done["sum"] = done.groupby("ticker")["magnitude"].cumsum()
    done["n"] = done.groupby("ticker").cumcount() + 1
    query = pd.DataFrame({"ticker": rows["ticker"], "t": pd.to_datetime(p, utc=True), "i": rows.index}).sort_values("t")
    known = pd.merge_asof(query, done.rename(columns={"clock_start": "t"})[["ticker", "t", "sum", "n"]].sort_values("t"),
                          on="t", by="ticker", allow_exact_matches=False).set_index("i").reindex(rows.index)
    out["usual_reaction"] = (known["sum"] / known["n"]).to_numpy()
    out["n_past_events"] = known["n"].fillna(0).to_numpy()
    return out.astype(float)
