"""Trading sessions, read off the market symbol's own bars, so holidays and half days need no table."""

from __future__ import annotations

import numpy as np
import pandas as pd

ET = "America/New_York"
BAR = pd.Timedelta(minutes=5)


def to_ns(times) -> np.ndarray:
    """Timestamps as integer nanoseconds since 1970 (UTC), whatever unit or timezone they came in."""
    return pd.DatetimeIndex(pd.to_datetime(times, utc=True)).as_unit("ns").asi8


def build_calendar(market_bars: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day: `date`, `open` and `close` (UTC timestamps).

    A day is a trading day if the market symbol has a 9:30 bar. It is a half day (close 13:00) if
    trading has all but stopped by 14:00 (the 14:00 bar has under 5% of the 12:55 bar's volume).
    """
    local = market_bars["t"].dt.tz_convert(ET)
    frame = pd.DataFrame({"date": local.dt.date, "hhmm": local.dt.hour * 100 + local.dt.minute, "v": market_bars["v"].to_numpy()})
    volume = frame[frame["hhmm"].isin([930, 1255, 1400])].pivot_table(index="date", columns="hhmm", values="v", aggfunc="sum")
    volume = volume.reindex(columns=[930, 1255, 1400]).fillna(0)
    volume = volume[volume[930] > 0]
    half = volume[1400] < 0.05 * volume[1255]
    days = pd.to_datetime(pd.Series(volume.index))
    opens = (days + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize(ET).dt.tz_convert("UTC")
    hours = np.where(half.to_numpy(), 13, 16)
    closes = (days + pd.to_timedelta(hours, unit="h")).dt.tz_localize(ET).dt.tz_convert("UTC")
    return pd.DataFrame({"date": volume.index, "open": opens.to_numpy(), "close": closes.to_numpy(), "half_day": half.to_numpy()})


def clock_start(times: pd.Series, calendar: pd.DataFrame) -> pd.DataFrame:
    """For each news time: the first moment a trade could react to it, and which session it arrived in.

    - regular  (open <= t < close): the next 5-minute bar after the article
    - pre      (same day, before the open): that day's open
    - after    (after the close, overnight, weekend, holiday): the next trading day's open
    News in the last minutes of trading, whose next bar would be the close, counts as `after`.
    Times past the last known session get NaT.
    """
    t = pd.DatetimeIndex(times).tz_convert("UTC").as_unit("ns")
    opens = pd.DatetimeIndex(calendar["open"]).tz_convert("UTC").as_unit("ns")
    closes = pd.DatetimeIndex(calendar["close"]).tz_convert("UTC").as_unit("ns")
    day = np.searchsorted(opens.asi8, t.asi8, side="right") - 1           # latest session that has opened
    in_day = day >= 0
    close_of_day = closes.asi8[np.clip(day, 0, None)]
    next_bar = (t.floor("5min") + BAR).asi8
    regular = in_day & (t.asi8 < close_of_day) & (next_bar < close_of_day)

    nxt = np.searchsorted(opens.asi8, t.asi8, side="right")               # next session to open
    has_next = nxt < len(opens)
    next_open = opens.asi8[np.clip(nxt, 0, len(opens) - 1)]
    start = np.where(regular, next_bar, np.where(has_next, next_open, np.iinfo("int64").min))
    start = pd.DatetimeIndex(start, tz="UTC")

    same_day = t.tz_convert(ET).normalize() == start.tz_convert(ET).normalize()
    session = np.where(regular, "regular", np.where(same_day, "pre", "after"))
    out = pd.DataFrame({"clock_start": start, "session": session}, index=times.index)
    out.loc[~regular & ~has_next, "session"] = None
    return out
