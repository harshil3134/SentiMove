"""Turn articles into news events: one row = "stock X got news, and trading could react from time S".

Steps: drop round-up articles, work out when the clock starts for each article, merge articles on
one stock that share a clock start or follow within EVENT_MERGE_MINUTES, then add one control row per
event at a time with no news nearby.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from sentimove.data.calendar import ET, build_calendar, clock_start, to_ns
from sentimove.events.targets import add_targets, regular_bars
from sentimove.data.universe import pick_tickers

# Lists written about many stocks at once, mostly because those stocks already moved.
ROUNDUP_PATTERN = (
    r"stocks? (?:moving|to watch|that|which|making)|movers|gainers|losers|52-week|"
    r"mid-?(?:day|morning|afternoon) market|market (?:update|wrap|in \d|clubhouse)|"
    r"top (?:upgrades|downgrades|ratings|trending|wallstreetbets|wall street bets)|"
    r"price target changes|earnings scheduled|week ahead|before the bell|option alert recap|"
    r"bulls and bears|picks and pans|whale|most-searched"
)


def is_roundup(news: pd.DataFrame, max_symbols: int) -> pd.Series:
    many = news["symbols"].map(len) > max_symbols
    listy = news["headline"].str.contains(ROUNDUP_PATTERN, case=False, regex=True, na=False)
    return many | listy


def merge_articles(articles: pd.DataFrame, merge_minutes: int) -> pd.DataFrame:
    """`articles` (one ticker; columns id, created_at, clock_start, session) -> one row per event.

    An event is anchored on its first article. Articles with the same clock start belong to it
    (`article_ids`, usable as features). Later articles whose clock starts within `merge_minutes`
    are absorbed and only counted (`n_followups`): they arrive after the clock started, so nothing
    about them may be used to predict.
    """
    articles = articles.sort_values(["clock_start", "created_at"])
    window = pd.Timedelta(minutes=merge_minutes)
    rows, anchor = [], None
    for art in articles.itertuples(index=False):
        if anchor is not None and art.clock_start == anchor["clock_start"]:
            anchor["article_ids"].append(art.id)
        elif anchor is not None and art.clock_start < anchor["clock_start"] + window:
            anchor["n_followups"] += 1
        else:
            anchor = {"event_time": art.created_at, "clock_start": art.clock_start, "session": art.session,
                      "article_ids": [art.id], "n_followups": 0}
            rows.append(anchor)
    events = pd.DataFrame(rows, columns=["event_time", "clock_start", "session", "article_ids", "n_followups"])
    events["n_articles"] = events["article_ids"].map(len)
    return events


def pick_controls(events: pd.DataFrame, article_starts: pd.Series, calendar: pd.DataFrame,
                  rng: np.random.Generator, quiet_minutes: int = 60, tries: int = 20) -> pd.DataFrame:
    """One control per event: same time of day, another trading day of the same year, with no article
    (round-ups included) starting its clock within `quiet_minutes` either side.

    The control also gets a pretend publication time (`event_time`): as long before its clock start
    as the real article was, but never earlier than the previous close. Features are split at that
    time for news and control rows alike, so the two stay comparable.
    """
    opens, closes = to_ns(calendar["open"]), to_ns(calendar["close"])
    years = pd.DatetimeIndex(calendar["open"]).tz_convert(ET).year.to_numpy()
    starts = np.sort(to_ns(article_starts))
    quiet = pd.Timedelta(minutes=quiet_minutes).value
    event_starts = to_ns(events["clock_start"])
    day_of = np.searchsorted(opens, event_starts, side="right") - 1
    offsets = event_starts - opens[day_of]
    delays = event_starts - to_ns(events["event_time"])
    taken, rows = set(), []
    for session, year, offset, delay in zip(events["session"], years[day_of], offsets, delays):
        pool = np.flatnonzero(years == year)
        for day in rng.choice(pool, size=min(tries, len(pool)), replace=False):
            start = int(opens[day] + offset)
            if start >= closes[day] or start in taken:
                continue
            lo, hi = np.searchsorted(starts, [start - quiet, start + quiet + 1])
            if lo == hi:
                taken.add(start)
                published = max(start - int(delay), int(closes[day - 1])) if day > 0 else start - int(delay)
                rows.append({"event_time": pd.Timestamp(published, tz="UTC"), "clock_start": pd.Timestamp(start, tz="UTC"), "session": session})
                break
    controls = pd.DataFrame(rows, columns=["event_time", "clock_start", "session"])
    for col in ("event_time", "clock_start"):
        controls[col] = pd.to_datetime(controls[col], utc=True)
    controls["article_ids"] = [[] for _ in range(len(controls))]
    controls["n_followups"] = 0
    controls["n_articles"] = 0
    return controls


def build_ticker(ticker: str, news: pd.DataFrame, bars: pd.DataFrame, market: pd.DataFrame,
                 calendar: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    news = news[(news["created_at"] >= pd.Timestamp(config.STUDY_START, tz="UTC"))].copy()
    news[["clock_start", "session"]] = clock_start(news["created_at"], calendar)
    news = news.dropna(subset=["session"])
    kept = news[~is_roundup(news, config.ROUNDUP_MAX_SYMBOLS)]
    events = merge_articles(kept, config.EVENT_MERGE_MINUTES)
    events["is_control"] = False
    controls = pick_controls(events, news["clock_start"], calendar, rng)
    controls["is_control"] = True
    rows = pd.concat([events, controls], ignore_index=True)
    rows.insert(0, "ticker", ticker)
    rows = add_targets(rows, bars, market, calendar, config.MAIN_WINDOW_MINUTES)
    return rows.sort_values("clock_start").reset_index(drop=True)


def run() -> pd.DataFrame:
    tickers = pick_tickers(config.UNIVERSE_RANKING, config.N_TICKERS, config.INCLUDE_TICKERS, config.EXCLUDE_TICKERS)
    market_raw = pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet")
    calendar = build_calendar(market_raw)
    market = regular_bars(market_raw, calendar)
    rng = np.random.default_rng(config.SEED)
    parts = []
    for i, ticker in enumerate(tickers):
        news = pd.read_parquet(config.NEWS_DIR / f"{ticker}.parquet")
        bars = regular_bars(pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet"), calendar)
        parts.append(build_ticker(ticker, news, bars, market, calendar, rng))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(tickers)} tickers", flush=True)
    events = pd.concat(parts, ignore_index=True)
    config.EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(config.EVENTS_PATH, index=False)

    # Summary on development years only: the holdout is built but not looked at.
    dev = events[events["clock_start"] < pd.Timestamp(config.HOLDOUT_START, tz="UTC")]
    dev = dev.assign(kind=np.where(dev["is_control"], "control", "news"))
    summary = dev.groupby(["kind", "session"]).agg(
        rows=("ticker", "size"),
        with_60min_target=("excess_60", "count"),
        up_share=("direction", "mean"),
        typical_move_pct=("magnitude", "median"),
        typical_gap_pct=("gap", lambda s: s.abs().median()),
        typical_peak_pct=("peak", lambda s: s.abs().median()),
        typical_fade_pct=("fade", "median"),
    ).round(3)
    out = config.OUTPUT_DIR / "events"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv")
    print(f"{len(events):,} rows ({int((~events['is_control']).sum()):,} news events) -> {config.EVENTS_PATH}")
    print(f"half days found: {int(calendar['half_day'].sum())} of {len(calendar)} trading days")
    print("\nDevelopment years only (before the holdout):")
    print(summary.to_string())
    return events
