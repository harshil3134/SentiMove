"""What is known at the moment the clock starts. Nothing here may use a price or an article from
the clock start onward.

An article is published at time P and the clock starts at S (the next 5-minute bar, or the next
open). Prices between P and S already contain the market's first reaction, so the columns are split
at P into three groups:
  CONTEXT   the situation the news landed in: timing, earlier articles, price up to P
  CONTENT   what the news says: sentiment, headline type, how many stocks it tags, who wrote it
  REACTION  how far price and volume have moved between P and S
CONTEXT -> + CONTENT answers "does what the news says help, given the situation?".
+ REACTION answers "once the first reaction is visible, does the content still add anything?".
A bar counts as known at a moment only if it has fully closed by then (bar start + 5 min <= moment).

Target columns written here (never features): see `overnight_target`.
Control rows carry a pretend P (see events.pick_controls).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from sentimove.data.calendar import ET, build_calendar, to_ns
from sentimove.features.finbert import COLUMNS as FINBERT_COLUMNS, clean
from sentimove.features.sentiment import HEADLINE_TYPES, load_lm_words, score_headlines
from sentimove.events.targets import regular_bars
from sentimove.data.universe import pick_tickers

MIN = 60 * 1_000_000_000
BAR_NS = 5 * MIN
DAY_NS = 24 * 60 * MIN
STALE_NS = 5 * DAY_NS                      # a "last price" older than this is treated as missing

CONTEXT = [
    "is_pre", "is_after", "minutes_since_open", "weekday", "half_day", "delay_hours",
    "news_1h", "news_24h", "news_7d",
    "pre_ret_5", "pre_ret_30", "pre_ret_60", "since_open", "since_prev_close", "vol_20d", "rel_volume",
    "mkt_pre_ret_30", "mkt_since_prev_close",
]
REACTION = ["react_ret", "react_mkt", "react_volume"]
# CONTENT uses every article published up to the clock start. CONTENT_AT_PUBLICATION uses only the articles
# already published at P. They differ for news outside trading hours, where every article between
# the close and the next open shares one clock start: a study that predicts from P (overnight) must
# use CONTENT_AT_PUBLICATION, or it would read later headlines that describe the move it is predicting.
# The price path before the news, for the GRU: the last 12 bars closed by publication, oldest first,
# each as (return over that bar in %, volume relative to a normal bar).
N_STEPS = 12
SEQUENCE_STEPS = [[f"seq_ret_{i:02d}", f"seq_vol_{i:02d}"] for i in range(1, N_STEPS + 1)]
CONTENT = [
    "n_articles", "n_symbols", "has_summary", "is_newsdesk",
    "vader", "vader_min", "vader_max", "lm_tone", "lm_pos", "lm_neg", "lm_uncertain", "n_words",
    "fb_tone", "fb_tone_min", "fb_tone_max", "fb_neutral",          # FinBERT on the headline
    "fb_sum_tone", "sum_vader", "sum_lm_tone",                      # the summary; 0 when there is none (see has_summary)
    *[f"is_{name}" for name in HEADLINE_TYPES],
]
CONTENT_AT_PUBLICATION = [f"p_{c}" for c in CONTENT]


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


def price_context(start: np.ndarray, known: np.ndarray, bars: pd.DataFrame, regular: pd.DataFrame,
                  calendar: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Price features split at publication. `known` = publication time P, `start` = clock start S.

    `bars` = every bar including pre-market and after-hours; `regular` = trading hours only.
    Everything except the react_* columns uses only bars closed by P and sessions closed by P.
    """
    t, c, v = to_ns(bars["t"]), bars["c"].to_numpy(float), bars["v"].to_numpy(float)
    opens, closes = to_ns(calendar["open"]), to_ns(calendar["close"])
    daily = daily_table(regular, calendar)
    last_day = len(opens) - 1
    closed = np.searchsorted(closes, known, side="right") - 1          # last session that had closed by P
    has_closed = closed >= 0
    closed_c = np.clip(closed, 0, last_day)
    nxt = np.clip(closed + 1, 0, last_day)                             # daily stats here use days up to `closed`
    now = _price_at(t, c, known)
    out = pd.DataFrame(index=range(len(start)))
    for minutes in (5, 30, 60):
        out[f"{prefix}pre_ret_{minutes}"] = (now / _price_at(t, c, known - minutes * MIN) - 1) * 100
    # Move since today's open: only if P falls inside a session whose first bar has closed.
    sess = np.clip(np.searchsorted(opens, known, side="right") - 1, 0, last_day)
    inside = (known - BAR_NS >= opens[sess]) & (known < closes[sess])
    out[f"{prefix}since_open"] = np.where(inside, (now / daily["open"].to_numpy()[sess] - 1) * 100, 0.0)
    out[f"{prefix}since_prev_close"] = np.where(has_closed, (now / daily["close"].to_numpy()[closed_c] - 1) * 100, np.nan)
    out[f"{prefix}vol_20d"] = daily["vol_20d"].to_numpy()[nxt]
    usual = daily["avg_volume"].to_numpy()[nxt]
    cum = np.concatenate([[0.0], np.cumsum(v)])
    lo = np.searchsorted(t, known - 30 * MIN, side="left")
    hi = _last_closed(t, known) + 1
    out[f"{prefix}rel_volume"] = (cum[np.maximum(hi, lo)] - cum[lo]) / (usual / 13)      # 13 half-hours in a trading day
    # Reaction so far: from the last price before P to the last price before S.
    out[f"{prefix}react_ret"] = (_price_at(t, c, start) / now - 1) * 100
    hi_start = np.maximum(_last_closed(t, start) + 1, hi)
    n_bars = hi_start - hi
    per_bar = (cum[hi_start] - cum[hi]) / np.maximum(n_bars, 1)
    out[f"{prefix}react_volume"] = np.where(n_bars > 0, per_bar / (usual / 78), 0.0)     # 78 five-minute bars in a day
    return out


def last_trade_time(bars: pd.DataFrame, moment: np.ndarray) -> np.ndarray:
    """When the last price known at `moment` was set: the end of the last bar closed by then.
    In thin after-hours trading this can be hours before `moment`."""
    t = to_ns(bars["t"])
    i = _last_closed(t, moment)
    return np.where(i >= 0, t[np.clip(i, 0, None)] + BAR_NS, moment)


def move_to_open(start: np.ndarray, since: np.ndarray, bars: pd.DataFrame, regular: pd.DataFrame) -> np.ndarray:
    """Return (%) from the last price known at `since` to the open of the regular bar at `start`."""
    t, c = to_ns(bars["t"]), bars["c"].to_numpy(float)
    rt, ro = to_ns(regular["t"]), regular["o"].to_numpy(float)
    at = np.clip(np.searchsorted(rt, start, side="left"), 0, len(rt) - 1)
    return np.where(rt[at] == start, (ro[at] / _price_at(t, c, since) - 1) * 100, np.nan)


def overnight_target(start: np.ndarray, known: np.ndarray, bars: pd.DataFrame, regular: pd.DataFrame,
                     market: pd.DataFrame, market_regular: pd.DataFrame) -> pd.DataFrame:
    """Target for the overnight study (never a feature).

    to_open      the stock's move from its last price known at P to the open at S
    to_open_mkt  the market's move over the SAME window: from when that last stock price was set
                 (not from P) to the open. If the stock has not traded since 16:00 while the market
                 has moved, measuring the market from P would make the stock's catch-up at the open
                 look like a predictable news effect.
    """
    since = last_trade_time(bars, known)
    own = move_to_open(start, known, bars, regular)
    mkt = move_to_open(start, since, market, market_regular)
    return pd.DataFrame({"to_open": own, "to_open_mkt": mkt, "excess_to_open": own - mkt,
                         "stale_hours": (known - since) / (60 * MIN)})


def price_path(known: np.ndarray, bars: pd.DataFrame, regular: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """The last N_STEPS bars that had closed by publication. A bar is missing (NaN) if it or the bar
    before it is more than four days older than the publication time."""
    t, c, v = to_ns(bars["t"]), bars["c"].to_numpy(float), bars["v"].to_numpy(float)
    closes = to_ns(calendar["close"])
    usual = daily_table(regular, calendar)["avg_volume"].to_numpy()
    nxt = np.clip(np.searchsorted(closes, known, side="right"), 0, len(closes) - 1)
    last = _last_closed(t, known)
    idx = last[:, None] - np.arange(N_STEPS - 1, -1, -1)[None, :]            # oldest ... newest
    ok = (idx >= 1) & (known[:, None] - t[np.clip(idx - 1, 0, None)] <= 4 * DAY_NS)
    safe = np.clip(idx, 1, None)
    ret = np.where(ok, (c[safe] / c[safe - 1] - 1) * 100, np.nan)
    vol = np.where(ok, v[safe] / (usual[nxt][:, None] / 78), np.nan)
    out = pd.DataFrame(index=range(len(known)))
    for i, (ret_col, vol_col) in enumerate(SEQUENCE_STEPS):
        out[ret_col], out[vol_col] = ret[:, i], vol[:, i]
    return out


def attention(known: np.ndarray, article_times: np.ndarray) -> pd.DataFrame:
    """How many articles (round-ups included) named this stock before this one was published."""
    times = np.sort(article_times)
    upto = np.searchsorted(times, known, side="left")
    out = pd.DataFrame(index=range(len(known)))
    for name, span in (("news_1h", 60 * MIN), ("news_24h", DAY_NS), ("news_7d", 7 * DAY_NS)):
        out[name] = upto - np.searchsorted(times, known - span, side="left")
    return out


def published_at(rows: pd.DataFrame) -> np.ndarray:
    """Publication time P of each row; the clock start where a row has none."""
    return to_ns(rows["event_time"].fillna(rows["clock_start"]))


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
    out["delay_hours"] = (start - published_at(rows)) / (60 * MIN)      # how long the news waited for the clock
    return out


def content(rows: pd.DataFrame, news: pd.DataFrame, lm_words: dict, finbert: pd.DataFrame | None = None) -> pd.DataFrame:
    """Scores of the articles each event holds at its clock start, averaged. Control rows get zeros.

    `finbert` is the per-article table from the finbert stage (indexed by id). Summary scores are
    averaged over the articles that have a summary, and are 0 when none does.
    """
    columns = [c for c in CONTENT if c != "n_articles"]            # n_articles is already on the event row
    out = pd.DataFrame(0.0, index=range(len(rows)), columns=columns)
    pairs = rows["article_ids"].reset_index(drop=True).explode().dropna()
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


def content_at_publication(rows: pd.DataFrame, news: pd.DataFrame, lm_words: dict, finbert: pd.DataFrame | None = None) -> pd.DataFrame:
    """Like `content`, but built only from the articles already published at P (columns `p_*`)."""
    created = dict(zip(news["id"].to_numpy(), to_ns(news["created_at"])))
    never = np.iinfo("int64").max
    ids = [[i for i in group if created.get(i, never) <= p] for group, p in zip(rows["article_ids"], published_at(rows))]
    known = rows.assign(article_ids=ids, n_articles=[len(group) for group in ids])
    out = content(known, news, lm_words, finbert)
    out.insert(0, "n_articles", known["n_articles"].to_numpy(float))
    return out[CONTENT].add_prefix("p_")


def build_ticker(rows: pd.DataFrame, news: pd.DataFrame, bars: pd.DataFrame, market: pd.DataFrame,
                 calendar: pd.DataFrame, lm_words: dict, finbert: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    start, known = to_ns(rows["clock_start"]), published_at(rows)
    bars, market = bars.sort_values("t"), market.sort_values("t")
    own = price_context(start, known, bars, regular_bars(bars, calendar), calendar)
    mkt = price_context(start, known, market, regular_bars(market, calendar), calendar, prefix="mkt_")
    mkt = mkt[["mkt_pre_ret_30", "mkt_since_prev_close", "mkt_react_ret"]].rename(columns={"mkt_react_ret": "react_mkt"})
    regular = regular_bars(bars, calendar)
    parts = [rows, timing(rows, calendar), attention(known, to_ns(news["created_at"])), own, mkt,
             content(rows, news, lm_words, finbert), content_at_publication(rows, news, lm_words, finbert),
             price_path(known, bars, regular, calendar),
             overnight_target(start, known, bars, regular, market, regular_bars(market, calendar))]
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
    table = pd.concat(parts, ignore_index=True).sort_values(["clock_start", "ticker", "is_control"], kind="stable").reset_index(drop=True)
    table.to_parquet(config.FEATURES_PATH, index=False)
    missing = table[CONTEXT + CONTENT + REACTION].isna().mean()
    print(f"{len(table):,} rows, {len(CONTEXT)} context + {len(CONTENT)} content + {len(REACTION)} reaction features -> {config.FEATURES_PATH}")
    print("share missing (only columns with any):")
    print(missing[missing > 0].round(4).to_string())
    return table
