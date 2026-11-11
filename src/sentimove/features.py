"""What is known at the moment the clock starts. Nothing here may use a price or an article from
the clock start onward.

Two groups of columns:
  CONTEXT  timing, attention and price before the news: "news arrived, and here is the situation"
  CONTENT  what the news says: sentiment, headline type, how many stocks it tags, who wrote it
Comparing a model on CONTEXT with one on CONTEXT + CONTENT answers "does what the news says help?".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from sentimove.market_calendar import ET, build_calendar, to_ns
from sentimove.finbert import COLUMNS as FINBERT_COLUMNS, clean
from sentimove.sentiment import HEADLINE_TYPES, load_lm_words, score_headlines
from sentimove.targets import regular_bars
from sentimove.universe import pick_tickers

MIN = 60 * 1_000_000_000
BAR_NS = 5 * MIN
DAY_NS = 24 * 60 * MIN
STALE_NS = 5 * DAY_NS                      # a "last price" older than this is treated as missing

CONTEXT = [
    "is_pre", "is_after", "minutes_since_open", "weekday", "half_day",
    "news_1h", "news_24h", "news_7d",
    "pre_ret_5", "pre_ret_30", "pre_ret_60", "since_open", "since_prev_close", "vol_20d", "rel_volume",
    "mkt_pre_ret_30", "mkt_since_prev_close",
]
CONTENT = [
    "n_articles", "delay_hours", "n_symbols", "has_summary", "is_newsdesk",
    "vader", "vader_min", "vader_max", "lm_tone", "lm_pos", "lm_neg", "lm_uncertain", "n_words",
    "fb_tone", "fb_tone_min", "fb_tone_max", "fb_neutral",          # FinBERT on the headline
    "fb_sum_tone", "sum_vader", "sum_lm_tone",                      # the summary; 0 when there is none (see has_summary)
    *[f"is_{name}" for name in HEADLINE_TYPES],
]


def _last_closed(t: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """Index of the last bar that has fully closed by `moment` (a bar at t covers t .. t+5min); -1 if none."""
    return np.searchsorted(t, moment - BAR_NS, side="right") - 1


def _price_at(t: np.ndarray, c: np.ndarray, moment: np.ndarray) -> np.ndarray:
    i = _last_closed(t, moment)
    safe = np.clip(i, 0, None)
    fresh = (i >= 0) & (moment - t[safe] <= STALE_NS)
    return np.where(fresh, c[safe], np.nan)


def daily_table(regular: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Per trading day of the calendar: that day's open, close and volume, plus what was known
    before the day began (previous close, 20-day volatility, 20-day average volume)."""
    date = regular["t"].dt.tz_convert(ET).dt.date
    daily = regular.groupby(date).agg(open=("o", "first"), close=("c", "last"), volume=("v", "sum"))
    daily = daily.reindex(calendar["date"])
    ret = daily["close"].pct_change(fill_method=None) * 100
    daily["prev_close"] = daily["close"].shift(1)
    daily["vol_20d"] = ret.rolling(20, min_periods=10).std().shift(1)
    daily["avg_volume"] = daily["volume"].rolling(20, min_periods=10).mean().shift(1)
    return daily.reset_index(drop=True)


def price_context(start: np.ndarray, bars: pd.DataFrame, regular: pd.DataFrame, calendar: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """`bars` = every bar including pre-market and after-hours; `regular` = trading hours only."""
    t, c, v = to_ns(bars["t"]), bars["c"].to_numpy(float), bars["v"].to_numpy(float)
    opens = to_ns(calendar["open"])
    day = np.clip(np.searchsorted(opens, start, side="right") - 1, 0, None)
    daily = daily_table(regular, calendar)
    now = _price_at(t, c, start)
    out = pd.DataFrame(index=range(len(start)))
    for minutes in (5, 30, 60):
        out[f"{prefix}pre_ret_{minutes}"] = (now / _price_at(t, c, start - minutes * MIN) - 1) * 100
    at_open = start == opens[day]
    today_open = daily["open"].to_numpy()[day]
    out[f"{prefix}since_open"] = np.where(at_open, 0.0, (now / today_open - 1) * 100)   # today's open is unknown at the open
    out[f"{prefix}since_prev_close"] = (now / daily["prev_close"].to_numpy()[day] - 1) * 100
    out[f"{prefix}vol_20d"] = daily["vol_20d"].to_numpy()[day]
    cum = np.concatenate([[0.0], np.cumsum(v)])
    lo = np.searchsorted(t, start - 30 * MIN, side="left")
    hi = _last_closed(t, start) + 1
    recent = cum[np.maximum(hi, lo)] - cum[lo]
    out[f"{prefix}rel_volume"] = recent / (daily["avg_volume"].to_numpy()[day] / 13)   # 13 half-hours in a trading day
    return out


def attention(start: np.ndarray, article_times: np.ndarray) -> pd.DataFrame:
    """How many articles (round-ups included) named this stock before the clock started."""
    times = np.sort(article_times)
    upto = np.searchsorted(times, start, side="left")
    out = pd.DataFrame(index=range(len(start)))
    for name, span in (("news_1h", 60 * MIN), ("news_24h", DAY_NS), ("news_7d", 7 * DAY_NS)):
        out[name] = upto - np.searchsorted(times, start - span, side="left")
    return out


def timing(rows: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    start = to_ns(rows["clock_start"])
    opens = to_ns(calendar["open"])
    day = np.clip(np.searchsorted(opens, start, side="right") - 1, 0, None)
    out = pd.DataFrame(index=range(len(rows)))
    out["is_pre"] = (rows["session"].to_numpy() == "pre").astype(float)
    out["is_after"] = (rows["session"].to_numpy() == "after").astype(float)
    out["minutes_since_open"] = (start - opens[day]) / MIN
    out["weekday"] = pd.DatetimeIndex(rows["clock_start"]).tz_convert(ET).day_of_week
    out["half_day"] = calendar["half_day"].to_numpy()[day].astype(float)
    return out


def content(rows: pd.DataFrame, news: pd.DataFrame, lm_words: dict, finbert: pd.DataFrame | None = None) -> pd.DataFrame:
    """Scores of the articles each event holds at its clock start, averaged. Control rows get zeros.

    `finbert` is the per-article table from the finbert stage (indexed by id). Summary scores are
    averaged over the articles that have a summary, and are 0 when none does.
    """
    columns = [c for c in CONTENT if c != "n_articles"]            # n_articles is already on the event row
    out = pd.DataFrame(0.0, index=range(len(rows)), columns=columns)
    pairs = rows["article_ids"].reset_index(drop=True).explode().dropna()
    out["delay_hours"] = (to_ns(rows["clock_start"]) - to_ns(rows["event_time"].fillna(rows["clock_start"]))) / (60 * MIN)
    if pairs.empty:
        return out
    pairs = pd.DataFrame({"row": pairs.index, "id": pairs.astype("int64").to_numpy()})
    news = news.drop_duplicates("id").set_index("id")
    used = news.loc[pairs["id"].unique()]
    scores = score_headlines(used["headline"], lm_words)
    scores["n_symbols"] = used["symbols"].map(len)
    summary = used["summary"].map(clean)
    has_summary = summary.str.len() > 0
    scores["has_summary"] = has_summary.astype(float)
    summary_scores = score_headlines(summary[has_summary], lm_words)
    scores["sum_vader"] = summary_scores["vader"].astype(float)     # NaN where there is no summary
    scores["sum_lm_tone"] = summary_scores["lm_tone"].astype(float)
    fb = finbert.reindex(used.index) if finbert is not None else pd.DataFrame(np.nan, index=used.index, columns=FINBERT_COLUMNS)
    scores["fb_tone"] = fb["head_pos"] - fb["head_neg"]
    scores["fb_neutral"] = fb["head_neu"]
    scores["fb_sum_tone"] = fb["sum_pos"] - fb["sum_neg"]
    scores["is_newsdesk"] = used["author"].fillna("").str.contains("newsdesk", case=False).astype(float)
    joined = pairs.join(scores, on="id")
    mean = joined.drop(columns="id").groupby("row").mean()
    mean["vader_min"] = joined.groupby("row")["vader"].min()
    mean["vader_max"] = joined.groupby("row")["vader"].max()
    mean["fb_tone_min"] = joined.groupby("row")["fb_tone"].min()
    mean["fb_tone_max"] = joined.groupby("row")["fb_tone"].max()
    for col in mean.columns:
        out.loc[mean.index, col] = mean[col].fillna(0.0).to_numpy()   # the mean skips missing scores; all missing -> 0
    return out


def build_ticker(rows: pd.DataFrame, news: pd.DataFrame, bars: pd.DataFrame, market: pd.DataFrame,
                 calendar: pd.DataFrame, lm_words: dict, finbert: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    start = to_ns(rows["clock_start"])
    bars, market = bars.sort_values("t"), market.sort_values("t")
    own = price_context(start, bars, regular_bars(bars, calendar), calendar)
    mkt = price_context(start, market, regular_bars(market, calendar), calendar, prefix="mkt_")
    parts = [rows, timing(rows, calendar), attention(start, to_ns(news["created_at"])), own,
             mkt[["mkt_pre_ret_30", "mkt_since_prev_close"]], content(rows, news, lm_words, finbert)]
    return pd.concat(parts, axis=1)


def run() -> pd.DataFrame:
    events = pd.read_parquet(config.EVENTS_PATH)
    market = pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet")
    calendar = build_calendar(market)
    lm_words = load_lm_words(config.LM_DICTIONARY)
    finbert = pd.read_parquet(config.FINBERT_PATH) if config.FINBERT_PATH.exists() else None
    if finbert is None:
        print("No FinBERT scores found (run the finbert stage first); fb_* features will be 0.")
    tickers = pick_tickers(config.UNIVERSE_RANKING, config.N_TICKERS, config.INCLUDE_TICKERS, config.EXCLUDE_TICKERS)
    parts = []
    for i, ticker in enumerate(tickers):
        news = pd.read_parquet(config.NEWS_DIR / f"{ticker}.parquet")
        bars = pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet")
        parts.append(build_ticker(events[events["ticker"] == ticker], news, bars, market, calendar, lm_words, finbert))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(tickers)} tickers", flush=True)
    table = pd.concat(parts, ignore_index=True).sort_values("clock_start").reset_index(drop=True)
    table.to_parquet(config.FEATURES_PATH, index=False)
    missing = table[CONTEXT + CONTENT].isna().mean()
    print(f"{len(table):,} rows, {len(CONTEXT)} context + {len(CONTENT)} content features -> {config.FEATURES_PATH}")
    print("share missing (only columns with any):")
    print(missing[missing > 0].round(4).to_string())
    return table
