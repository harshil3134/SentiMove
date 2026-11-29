"""What happened after the clock started. All returns are in percent.

excess_60   stock's return over the main window minus the market's
direction   1 if excess_60 > 0, else 0
magnitude   size of excess_60
ret_close   return from the clock start to that day's close (excess_close: minus the market)
peak        largest move reached between the clock start and the close (signed)
fade        how much of that peak was given back by the close (5% peak, 2% at close -> 3)
gap         previous close -> the open the clock starts at; only for news outside trading hours

The 60-minute targets are missing when the window would run past the close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BAR_NS = pd.Timedelta(minutes=5).value
TARGET_COLUMNS = ["ret_60", "mkt_60", "excess_60", "direction", "magnitude", "ret_close", "excess_close", "peak", "fade", "gap"]


def regular_bars(bars: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Keep bars inside regular trading hours, sorted by time."""
    bars = bars.sort_values("t")
    t = pd.DatetimeIndex(bars["t"]).tz_convert("UTC").as_unit("ns").asi8
    opens = pd.DatetimeIndex(calendar["open"]).tz_convert("UTC").as_unit("ns").asi8
    closes = pd.DatetimeIndex(calendar["close"]).tz_convert("UTC").as_unit("ns").asi8
    day = np.searchsorted(opens, t, side="right") - 1
    keep = (day >= 0) & (t < closes[np.clip(day, 0, None)])
    return bars[keep].reset_index(drop=True)


def _window_returns(t, o, c, start, end):
    """Return from the open of the bar at `start` to the close of the last bar before `end`."""
    first = np.searchsorted(t, start, side="left")
    last = np.searchsorted(t, end, side="left") - 1
    ok = (first < len(t)) & (last >= first)
    first_c, last_c = np.clip(first, 0, len(t) - 1), np.clip(last, 0, len(t) - 1)
    ok &= t[first_c] == start
    ret = np.where(ok, (c[last_c] / o[first_c] - 1) * 100, np.nan)
    return ret, first_c, last_c, ok


def add_targets(rows: pd.DataFrame, bars: pd.DataFrame, market: pd.DataFrame, calendar: pd.DataFrame,
                window_minutes: int) -> pd.DataFrame:
    """`bars` and `market` must already be regular-hours only (see `regular_bars`)."""
    rows = rows.copy()
    start = pd.DatetimeIndex(rows["clock_start"]).tz_convert("UTC").as_unit("ns").asi8
    opens = pd.DatetimeIndex(calendar["open"]).tz_convert("UTC").as_unit("ns").asi8
    closes = pd.DatetimeIndex(calendar["close"]).tz_convert("UTC").as_unit("ns").asi8
    day = np.clip(np.searchsorted(opens, start, side="right") - 1, 0, None)
    close = closes[day]
    window_end = start + window_minutes * 60 * 1_000_000_000
    fits = window_end <= close

    def arrays(frame):
        t = pd.DatetimeIndex(frame["t"]).tz_convert("UTC").as_unit("ns").asi8
        return t, frame["o"].to_numpy(float), frame["h"].to_numpy(float), frame["l"].to_numpy(float), frame["c"].to_numpy(float)

    t, o, h, l, c = arrays(bars)
    mt, mo, _, _, mc = arrays(market)

    ret_60, _, _, _ = _window_returns(t, o, c, start, window_end)
    mkt_60, _, _, _ = _window_returns(mt, mo, mc, start, window_end)
    rows["ret_60"] = np.where(fits, ret_60, np.nan)
    rows["mkt_60"] = np.where(fits, mkt_60, np.nan)
    rows["excess_60"] = rows["ret_60"] - rows["mkt_60"]
    rows["direction"] = np.where(rows["excess_60"].notna(), (rows["excess_60"] > 0).astype(float), np.nan)
    rows["magnitude"] = rows["excess_60"].abs()

    ret_close, first, last, ok = _window_returns(t, o, c, start, close)
    mkt_close, _, _, _ = _window_returns(mt, mo, mc, start, close)
    rows["ret_close"] = ret_close
    rows["excess_close"] = ret_close - mkt_close

    peak = np.full(len(rows), np.nan)
    for i in np.flatnonzero(ok):
        up = h[first[i]:last[i] + 1].max() / o[first[i]] - 1
        down = l[first[i]:last[i] + 1].min() / o[first[i]] - 1
        peak[i] = (up if up >= -down else down) * 100
    rows["peak"] = peak
    rows["fade"] = np.abs(peak) - np.sign(peak) * ret_close

    # Gap: only when the clock starts at an open, measured from the last regular bar before it.
    at_open = (start == opens[day]) & ok & (first > 0)
    prev = np.clip(first - 1, 0, None)
    recent = (start - t[prev]) < 5 * 24 * 3600 * 1_000_000_000
    rows["gap"] = np.where(at_open & recent, (o[first] / c[prev] - 1) * 100, np.nan)
    return rows
