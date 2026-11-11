import numpy as np
import pandas as pd

from sentimove.evaluate import direction_scores, size_scores
from sentimove.features import CONTENT, CONTEXT, attention, build_ticker, content, price_context
from sentimove.market_calendar import build_calendar, to_ns
from sentimove.sentiment import score_headlines
from sentimove.splits import development_rows, walk_forward
from sentimove.targets import regular_bars

ET = "America/New_York"
LM = {"positive": {"STRONG", "GAINS"}, "negative": {"LOSS", "LAWSUIT"}, "uncertainty": {"MAY"}}


def et(text):
    return pd.Timestamp(text, tz=ET).tz_convert("UTC")


def make_bars(symbol="XYZ", n_days=30, seed=0):
    """Random-walk 5-minute bars, 8:00-17:00, so pre-market and after-hours bars exist."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    times = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{d:%Y-%m-%d} 08:00", f"{d:%Y-%m-%d} 16:55", freq="5min", tz=ET) for d in days]))
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(times))))
    return pd.DataFrame({"symbol": symbol, "t": times.tz_convert("UTC"), "o": np.roll(close, 1), "h": close * 1.001,
                         "l": close * 0.999, "c": close, "v": rng.integers(100, 1000, len(times)), "n": 1, "vw": close})


def test_price_context_ignores_everything_from_the_clock_start_on():
    bars = make_bars()
    cal = build_calendar(make_bars("SPY", seed=1))
    starts = to_ns(pd.Series([et("2023-02-08 11:00"), et("2023-02-09 09:30")]))
    before = price_context(starts, bars, regular_bars(bars, cal), cal)
    changed = bars.copy()
    future = changed["t"] >= et("2023-02-08 11:00")
    changed.loc[future, ["o", "h", "l", "c"]] *= 3
    changed.loc[future, "v"] *= 50
    after = price_context(starts[:1], changed, regular_bars(changed, cal), cal)
    assert before.notna().all().all()
    pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])
    # The bar that ends exactly at the clock start is allowed; changing it must change the features.
    changed = bars.copy()
    changed.loc[changed["t"] == et("2023-02-08 10:55"), "c"] *= 1.05
    assert not np.isclose(price_context(starts[:1], changed, regular_bars(changed, cal), cal)["pre_ret_5"].iloc[0], before["pre_ret_5"].iloc[0])
    assert before["since_open"].iloc[1] == 0.0          # at the open, today's open price is not known yet


def test_attention_counts_only_earlier_articles():
    times = to_ns(pd.Series([et("2023-02-08 10:30"), et("2023-02-08 10:59"), et("2023-02-08 11:00"), et("2023-02-05 12:00"), et("2023-01-20 12:00")]))
    out = attention(to_ns(pd.Series([et("2023-02-08 11:00")])), times)
    assert out.iloc[0].tolist() == [2, 2, 3]


def test_headline_scores():
    scores = score_headlines(pd.Series(["Acme Reports Strong Q2 Gains, Raises Guidance", "Acme Hit With Lawsuit Over Loss", "Why Acme Shares Are Trading Lower Today"]), LM)
    assert scores["lm_tone"].tolist()[0] > 0 > scores["lm_tone"].tolist()[1]
    assert scores["is_earnings"].tolist() == [1, 0, 0] and scores["is_guidance"].iloc[0] == 1
    assert scores["is_legal"].tolist() == [0, 1, 0] and scores["is_reactive"].tolist() == [0, 0, 1]
    assert scores["vader"].iloc[0] > 0


def test_content_averages_event_articles_and_zeroes_controls():
    news = pd.DataFrame({"id": [1, 2, 3], "headline": ["Acme Strong Gains", "Acme Lawsuit Loss", "Unused Lawsuit"],
                         "summary": ["text", "", ""], "author": ["Benzinga Newsdesk", "Jo", "Jo"], "symbols": [["XYZ"], ["XYZ", "ABC", "DEF"], ["XYZ"]]})
    rows = pd.DataFrame({"article_ids": [[1, 2], []], "n_articles": [2, 0],
                         "event_time": [et("2023-02-08 08:30"), pd.NaT], "clock_start": [et("2023-02-08 09:30"), et("2023-02-09 09:30")]})
    out = content(rows, news, LM)
    assert out["n_symbols"].tolist() == [2.0, 0.0] and out["has_summary"].iloc[0] == 0.5 and out["is_newsdesk"].iloc[0] == 0.5
    assert np.isclose(out["lm_tone"].iloc[0], 0.0) and out["vader_min"].iloc[0] < 0 < out["vader_max"].iloc[0]
    assert out["delay_hours"].tolist() == [1.0, 0.0] and (out.iloc[1] == 0).all()


def test_build_ticker_has_every_feature_once():
    bars, spy = make_bars(), make_bars("SPY", seed=1)
    cal = build_calendar(spy)
    news = pd.DataFrame({"id": [1], "created_at": [et("2023-02-08 10:57")], "headline": ["Acme Strong Gains"], "summary": [""],
                         "author": ["Jo"], "symbols": [["XYZ"]]})
    rows = pd.DataFrame({"ticker": "XYZ", "event_time": [et("2023-02-08 10:57")], "clock_start": [et("2023-02-08 11:00")],
                         "session": ["regular"], "article_ids": [[1]], "n_followups": 0, "n_articles": 1, "is_control": False, "ret_60": [0.1]})
    table = build_ticker(rows, news, bars, spy, cal, LM)
    assert table.columns.is_unique and set(CONTEXT + CONTENT) <= set(table.columns)
    assert table["minutes_since_open"].iloc[0] == 90 and table["news_1h"].iloc[0] == 1


def test_walk_forward_trains_only_on_the_past_and_skips_a_day():
    start = pd.DatetimeIndex(["2021-06-01 10:00", "2021-12-31 10:00", "2022-01-03 10:00", "2022-12-30 10:00", "2023-01-03 10:00", "2024-01-02 10:00"], tz=ET)
    table = pd.DataFrame({"clock_start": start.tz_convert("UTC")})
    dev = development_rows(table, "2024-01-01")
    assert len(dev) == 5
    splits = {year: (list(tr), list(te)) for year, tr, te in walk_forward(dev, [2022, 2023])}
    assert splits[2022] == ([0], [2, 3])                 # 31 Dec is purged
    assert splits[2023] == ([0, 1, 2, 3], [4])


def test_scores():
    y = np.array([1, 0, 1, 0])
    assert direction_scores(y, np.array([0.9, 0.1, 0.8, 0.2]))["auroc"] == 1.0
    assert direction_scores(y, np.full(4, 0.5))["auroc"] == 0.5
    scores = size_scores(np.array([1.0, 3.0]), np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    assert scores["mae"] == 0.5 and np.isclose(scores["skill"], 0.75)
