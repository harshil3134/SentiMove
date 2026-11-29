import numpy as np
import pandas as pd

from sentimove.events.build import is_roundup, merge_articles, pick_controls
from sentimove.data.calendar import build_calendar, clock_start
from sentimove.events.targets import add_targets, regular_bars

ET = "America/New_York"
DAYS = ["2023-03-02", "2023-03-03", "2023-03-06", "2023-03-07"]   # Thu, Fri, Mon, Tue


def et(text):
    return pd.Timestamp(text, tz=ET).tz_convert("UTC")


def make_bars(symbol="XYZ", price=100.0, days=DAYS):
    """Flat price, 5-minute bars 9:30-16:00 plus one after-hours bar per day."""
    rows = []
    for day in days:
        times = pd.date_range(f"{day} 09:30", f"{day} 16:05", freq="5min", tz=ET)
        for t in times:
            rows.append({"symbol": symbol, "t": t.tz_convert("UTC"), "o": price, "h": price, "l": price, "c": price,
                         "v": 100, "n": 1, "vw": price})
    return pd.DataFrame(rows)


def calendar():
    return build_calendar(make_bars("SPY"))


def starts(*texts):
    times = pd.Series([et(t) for t in texts])
    return clock_start(times, calendar())


def test_calendar_days_and_hours():
    cal = calendar()
    assert [str(d) for d in cal["date"]] == DAYS
    assert cal["open"].iloc[0] == et("2023-03-02 09:30") and cal["close"].iloc[0] == et("2023-03-02 16:00")
    assert not cal["half_day"].any()


def test_half_day_closes_at_one():
    bars = make_bars("SPY")
    local = bars["t"].dt.tz_convert(ET)
    quiet = (local.dt.strftime("%Y-%m-%d") == "2023-03-03") & (local.dt.strftime("%H:%M") >= "13:00")
    bars.loc[quiet, "v"] = 1
    cal = build_calendar(bars)
    assert cal["half_day"].tolist() == [False, True, False, False]
    assert cal["close"].iloc[1] == et("2023-03-03 13:00")
    out = clock_start(pd.Series([et("2023-03-03 13:30")]), cal)
    assert out["clock_start"].iloc[0] == et("2023-03-06 09:30") and out["session"].iloc[0] == "after"


def test_news_during_trading_starts_at_next_bar():
    out = starts("2023-03-02 10:02:10", "2023-03-02 10:05:00")
    assert out["clock_start"].tolist() == [et("2023-03-02 10:05"), et("2023-03-02 10:10")]
    assert out["session"].tolist() == ["regular", "regular"]


def test_news_before_the_open_starts_at_that_open():
    out = starts("2023-03-03 07:15")
    assert out["clock_start"].iloc[0] == et("2023-03-03 09:30") and out["session"].iloc[0] == "pre"


def test_news_after_the_close_starts_next_trading_day():
    out = starts("2023-03-02 17:30", "2023-03-03 16:00", "2023-03-04 11:00", "2023-03-02 15:57")
    assert out["clock_start"].tolist() == [et("2023-03-03 09:30"), et("2023-03-06 09:30"),
                                           et("2023-03-06 09:30"), et("2023-03-03 09:30")]
    assert set(out["session"]) == {"after"}


def test_news_after_last_known_session_has_no_start():
    out = starts("2023-03-07 18:00")
    assert pd.isna(out["clock_start"].iloc[0]) and pd.isna(out["session"].iloc[0])


def test_roundups_are_flagged():
    news = pd.DataFrame({"headline": ["Acme Beats Q1 Estimates", "Stocks Moving In Friday's Session", "Sector Note"],
                         "symbols": [["XYZ"], ["XYZ"], list("ABCDEF")]})
    assert is_roundup(news, max_symbols=5).tolist() == [False, True, True]


def test_merge_same_start_and_followups():
    times = ["2023-03-02 10:01", "2023-03-02 10:03", "2023-03-02 10:20", "2023-03-02 11:00"]
    arts = pd.DataFrame({"id": [1, 2, 3, 4], "created_at": [et(t) for t in times]})
    arts[["clock_start", "session"]] = clock_start(arts["created_at"], calendar())
    events = merge_articles(arts, merge_minutes=30)
    assert events["article_ids"].tolist() == [[1, 2], [4]]
    assert events["n_followups"].tolist() == [1, 0]
    assert events["event_time"].iloc[0] == et("2023-03-02 10:01")


def test_targets_spike_and_fade():
    cal = calendar()
    bars = make_bars()
    local = bars["t"].dt.tz_convert(ET)
    day = local.dt.strftime("%Y-%m-%d") == "2023-03-02"
    hhmm = local.dt.strftime("%H:%M")
    bars.loc[day & (hhmm == "10:30"), ["h", "c"]] = 105.0                  # spike to +5%
    bars.loc[day & (hhmm > "10:30"), ["o", "h", "l", "c"]] = 102.0         # settles at +2%
    rows = pd.DataFrame({"clock_start": [et("2023-03-02 10:00"), et("2023-03-02 15:30"), et("2023-03-03 09:30")]})
    out = add_targets(rows, regular_bars(bars, cal), regular_bars(make_bars("SPY"), cal), cal, window_minutes=60)
    first = out.iloc[0]
    assert np.isclose(first["excess_60"], 2.0) and first["direction"] == 1 and np.isclose(first["magnitude"], 2.0)
    assert np.isclose(first["peak"], 5.0) and np.isclose(first["fade"], 3.0) and np.isclose(first["ret_close"], 2.0)
    assert np.isnan(first["gap"])
    late = out.iloc[1]                                                     # 60 minutes would pass the close
    assert np.isnan(late["excess_60"]) and np.isnan(late["direction"]) and np.isclose(late["ret_close"], 0.0)
    nxt = out.iloc[2]                                                      # open after a 102 close, back at 100
    assert np.isclose(nxt["gap"], (100 / 102 - 1) * 100)


def test_targets_never_use_after_hours_bars():
    cal = calendar()
    bars = make_bars()
    after = bars["t"].dt.tz_convert(ET).dt.strftime("%H:%M") >= "16:00"
    bars.loc[after, ["o", "h", "l", "c"]] = 500.0
    rows = pd.DataFrame({"clock_start": [et("2023-03-02 14:00"), et("2023-03-03 09:30")]})
    out = add_targets(rows, regular_bars(bars, cal), regular_bars(make_bars("SPY"), cal), cal, window_minutes=60)
    assert np.allclose(out[["ret_close", "peak", "gap"]].iloc[1], 0.0) and np.isclose(out["ret_close"].iloc[0], 0.0)


def test_controls_avoid_news_and_keep_time_of_day():
    cal = calendar()
    events = pd.DataFrame({"event_time": [et("2023-03-02 10:02")], "clock_start": [et("2023-03-02 10:05")], "session": ["regular"]})
    article_starts = pd.Series([et("2023-03-02 10:05"), et("2023-03-03 10:30"), et("2023-03-06 09:40")])
    controls = pick_controls(events, article_starts, cal, np.random.default_rng(0))
    assert len(controls) == 1
    assert controls["clock_start"].iloc[0] == et("2023-03-07 10:05")      # the only quiet day left
    assert controls["event_time"].iloc[0] == et("2023-03-07 10:02")       # same wait as the real article
    assert controls["n_articles"].iloc[0] == 0


def test_control_publication_never_before_the_previous_close():
    cal = calendar()
    # Friday-evening news judged at Monday's open waited 65 hours; a midweek control must not reach back that far.
    events = pd.DataFrame({"event_time": [et("2023-03-03 16:30")], "clock_start": [et("2023-03-06 09:30")], "session": ["after"]})
    controls = pick_controls(events, pd.Series([et("2023-03-06 09:30"), et("2023-03-02 09:30"), et("2023-03-03 09:30")]), cal, np.random.default_rng(0))
    assert controls["clock_start"].iloc[0] == et("2023-03-07 09:30")
    assert controls["event_time"].iloc[0] == et("2023-03-06 16:00")
