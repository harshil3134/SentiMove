import numpy as np
import pandas as pd

from sentimove.evaluation.metrics import direction_scores, size_scores
from sentimove.features.build import CONTENT, CONTENT_AT_PUBLICATION, CONTEXT, REACTION, SEQUENCE_STEPS, content_at_publication, attention, build_ticker, content, price_context, price_path, timing
from sentimove.data.calendar import build_calendar, to_ns
from sentimove.features.sentiment import score_headlines
from sentimove.evaluation.splits import development_rows, holdout_split, walk_forward
from sentimove.events.targets import regular_bars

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
    known = to_ns(pd.Series([et("2023-02-08 10:57"), et("2023-02-08 17:30")]))
    before = price_context(starts, known, bars, regular_bars(bars, cal), cal)
    changed = bars.copy()
    future = changed["t"] >= et("2023-02-08 11:00")
    changed.loc[future, ["o", "h", "l", "c"]] *= 3
    changed.loc[future, "v"] *= 50
    after = price_context(starts[:1], known[:1], changed, regular_bars(changed, cal), cal)
    assert before.notna().all().all()
    pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])


def test_price_before_the_news_stops_at_publication():
    """Article at 10:57, clock at 11:00. The 10:55 bar closes after publication: it may move the
    reaction columns but nothing else. The 10:50 bar closed before publication and may."""
    bars = make_bars()
    cal = build_calendar(make_bars("SPY", seed=1))
    start, known = to_ns(pd.Series([et("2023-02-08 11:00")])), to_ns(pd.Series([et("2023-02-08 10:57")]))
    base = price_context(start, known, bars, regular_bars(bars, cal), cal).iloc[0]
    changed = bars.copy()
    spot = changed["t"] == et("2023-02-08 10:55")
    changed.loc[spot, "c"] *= 1.05
    changed.loc[spot, "v"] *= 40
    moved = price_context(start, known, changed, regular_bars(changed, cal), cal).iloc[0]
    before_cols = [c for c in base.index if not c.startswith("react_")]
    pd.testing.assert_series_equal(base[before_cols], moved[before_cols])
    assert moved["react_ret"] > base["react_ret"] + 4 and moved["react_volume"] > base["react_volume"]
    changed = bars.copy()
    changed.loc[changed["t"] == et("2023-02-08 10:50"), "c"] *= 1.05
    assert price_context(start, known, changed, regular_bars(changed, cal), cal)["pre_ret_5"].iloc[0] > base["pre_ret_5"] + 4


def test_overnight_news_does_not_see_the_pre_market_before_it():
    """Published 17:30, clock at next 9:30. Bars after 17:30 are reaction, not context."""
    bars = make_bars()
    cal = build_calendar(make_bars("SPY", seed=1))
    start, known = to_ns(pd.Series([et("2023-02-09 09:30")])), to_ns(pd.Series([et("2023-02-08 16:30")]))
    base = price_context(start, known, bars, regular_bars(bars, cal), cal).iloc[0]
    changed = bars.copy()
    later = (changed["t"] >= et("2023-02-08 16:30")) & (changed["t"] < et("2023-02-09 09:30"))
    changed.loc[later, "c"] *= 0.9
    moved = price_context(start, known, changed, regular_bars(changed, cal), cal).iloc[0]
    before_cols = [c for c in base.index if not c.startswith("react_")]
    pd.testing.assert_series_equal(base[before_cols], moved[before_cols])
    assert moved["react_ret"] < base["react_ret"] - 9
    assert base["since_open"] == 0.0                     # published outside trading hours
    # since_prev_close is measured from the 16:00 close that had already happened at 16:30
    close = regular_bars(bars, cal).query("t < @et('2023-02-08 16:00')")["c"].iloc[-1]
    last = bars[bars["t"] == et("2023-02-08 16:25")]["c"].iloc[0]
    assert np.isclose(base["since_prev_close"], (last / close - 1) * 100)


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
    assert (out.iloc[1] == 0).all()
    cal = build_calendar(make_bars("SPY", seed=1))
    assert timing(rows.assign(session=["pre", "pre"]), cal)["delay_hours"].tolist() == [1.0, 0.0]


def test_build_ticker_has_every_feature_once():
    bars, spy = make_bars(), make_bars("SPY", seed=1)
    cal = build_calendar(spy)
    news = pd.DataFrame({"id": [1], "created_at": [et("2023-02-08 10:57")], "headline": ["Acme Strong Gains"], "summary": [""],
                         "author": ["Jo"], "symbols": [["XYZ"]]})
    rows = pd.DataFrame({"ticker": "XYZ", "event_time": [et("2023-02-08 10:57")], "clock_start": [et("2023-02-08 11:00")],
                         "session": ["regular"], "article_ids": [[1]], "n_followups": 0, "n_articles": 1, "is_control": False, "ret_60": [0.1]})
    table = build_ticker(rows, news, bars, spy, cal, LM)
    assert table.columns.is_unique and set(CONTEXT + CONTENT + CONTENT_AT_PUBLICATION + REACTION) <= set(table.columns)
    assert table["minutes_since_open"].iloc[0] == 90 and table["news_1h"].iloc[0] == 0   # its own article is not "earlier"
    assert np.isclose(table["delay_hours"].iloc[0], 0.05)


def test_walk_forward_trains_only_on_the_past_and_skips_a_day():
    start = pd.DatetimeIndex(["2021-06-01 10:00", "2021-12-31 10:00", "2022-01-03 10:00", "2022-12-30 10:00", "2023-01-03 10:00", "2024-01-02 10:00"], tz=ET)
    table = pd.DataFrame({"clock_start": start.tz_convert("UTC")})
    dev = development_rows(table, "2024-01-01")
    assert len(dev) == 5
    splits = {year: (list(tr), list(te)) for year, tr, te in walk_forward(dev, [2022, 2023])}
    assert splits[2022] == ([0], [2, 3])                 # 31 Dec is purged
    assert splits[2023] == ([0, 1, 2, 3], [4])
    (label, train, test), = holdout_split(table, "2024-01-01")
    assert label == "holdout" and list(train) == [0, 1, 2, 3, 4] and list(test) == [5]


def test_scores():
    y = np.array([1, 0, 1, 0])
    assert direction_scores(y, np.array([0.9, 0.1, 0.8, 0.2]))["auroc"] == 1.0
    assert direction_scores(y, np.full(4, 0.5))["auroc"] == 0.5
    scores = size_scores(np.array([1.0, 3.0]), np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    assert scores["mae"] == 0.5 and np.isclose(scores["skill"], 0.75)


def test_finbert_and_summary_scores_reach_the_event():
    news = pd.DataFrame({"id": [1, 2, 3], "headline": ["Acme Strong Gains", "Acme Lawsuit Loss", "Acme Update"],
                         "summary": ["Strong gains again", "   ", ""], "author": ["Jo", "Jo", "Jo"], "symbols": [["XYZ"]] * 3})
    finbert = pd.DataFrame({"head_pos": [0.9, 0.1, 0.2], "head_neg": [0.0, 0.7, 0.2], "head_neu": [0.1, 0.2, 0.6],
                            "sum_pos": [0.8, np.nan, np.nan], "sum_neg": [0.1, np.nan, np.nan], "sum_neu": [0.1, np.nan, np.nan]}, index=[1, 2, 3])
    rows = pd.DataFrame({"article_ids": [[1, 2], [3], []], "n_articles": [2, 1, 0],
                         "event_time": [et("2023-02-08 08:30")] * 2 + [pd.NaT], "clock_start": [et("2023-02-08 09:30")] * 3})
    out = content(rows, news, LM, finbert)
    first = out.iloc[0]
    assert np.isclose(first["fb_tone"], 0.15) and np.isclose(first["fb_tone_min"], -0.6) and np.isclose(first["fb_tone_max"], 0.9)
    assert first["has_summary"] == 0.5                                   # a blank summary is not a summary
    assert np.isclose(first["fb_sum_tone"], 0.7) and first["sum_lm_tone"] > 0   # only the article that has one
    assert out.loc[1, ["has_summary", "fb_sum_tone", "sum_vader"]].tolist() == [0.0, 0.0, 0.0]
    assert (out.iloc[2] == 0).all()
    assert content(rows, news, LM)["fb_tone"].tolist() == [0.0, 0.0, 0.0]       # no FinBERT table -> zeros


def test_finbert_article_scoring_skips_blank_summaries():
    from sentimove.features.finbert import score_articles
    calls = []
    def fake(texts):
        calls.append(list(texts))
        return np.tile([0.6, 0.3, 0.1], (len(texts), 1))
    arts = pd.DataFrame({"id": [7, 8], "headline": ["A &amp; B rise", "C falls"], "summary": ["It&#39;s up", None]})
    out = score_articles(arts, fake)
    assert calls == [["A & B rise", "C falls"], ["It's up"]]
    assert np.isclose(out.loc[7, "sum_pos"], 0.6) and np.isnan(out.loc[8, "sum_pos"]) and np.isclose(out.loc[8, "head_neg"], 0.3)


def test_price_path_stops_at_publication():
    bars = make_bars()
    cal = build_calendar(make_bars("SPY", seed=1))
    known = to_ns(pd.Series([et("2023-02-08 10:57")]))
    base = price_path(known, bars, regular_bars(bars, cal), cal)
    assert base.shape == (1, 24) and base.notna().all().all()
    newest, older = SEQUENCE_STEPS[-1][0], SEQUENCE_STEPS[-2][0]
    expected = (bars.loc[bars["t"] == et("2023-02-08 10:50"), "c"].iloc[0] / bars.loc[bars["t"] == et("2023-02-08 10:45"), "c"].iloc[0] - 1) * 100
    assert np.isclose(base[newest].iloc[0], expected)                    # 10:50 is the last bar closed by 10:57
    changed = bars.copy()
    changed.loc[changed["t"] >= et("2023-02-08 10:55"), ["c", "v"]] *= 7
    pd.testing.assert_frame_equal(base, price_path(known, changed, regular_bars(changed, cal), cal))
    assert base[older].iloc[0] != base[newest].iloc[0]


def test_overnight_target_measures_the_market_over_the_stock_window():
    """The stock last traded at 16:25; news at 19:00; clock at the next 9:30 open. The market's move
    must be measured from 16:30 (when the stock's last price was set), not from 19:00."""
    from sentimove.features.build import overnight_target
    bars, spy = make_bars(), make_bars("SPY", seed=1)
    cal = build_calendar(spy)
    bars = bars[~((bars["t"] > et("2023-02-08 16:25")) & (bars["t"] < et("2023-02-09 09:00")))]   # no stock trades after 16:25
    start, known = to_ns(pd.Series([et("2023-02-09 09:30")])), to_ns(pd.Series([et("2023-02-08 19:00")]))
    out = overnight_target(start, known, bars, regular_bars(bars, cal), spy, regular_bars(spy, cal)).iloc[0]
    close = lambda frame, when: frame.loc[frame["t"] == et(when), "c"].iloc[0]
    opened = lambda frame: frame.loc[frame["t"] == et("2023-02-09 09:30"), "o"].iloc[0]
    assert np.isclose(out["stale_hours"], 2.5)
    assert np.isclose(out["to_open"], (opened(bars) / close(bars, "2023-02-08 16:25") - 1) * 100)
    assert np.isclose(out["to_open_mkt"], (opened(spy) / close(spy, "2023-02-08 16:25") - 1) * 100)
    assert np.isclose(out["excess_to_open"], out["to_open"] - out["to_open_mkt"])
    assert not {"to_open", "to_open_mkt", "excess_to_open", "stale_hours"} & set(CONTEXT + CONTENT + CONTENT_AT_PUBLICATION + REACTION)


def test_content_at_publication_ignores_later_articles():
    """Overnight event: article 1 at 16:30, article 2 at 08:00 next day; both start the clock at 9:30.
    At P (16:30) only article 1 is known."""
    news = pd.DataFrame({"id": [1, 2], "created_at": [et("2023-02-08 16:30"), et("2023-02-09 08:00")],
                         "headline": ["Acme Strong Gains", "Acme Shares Are Trading Higher Premarket"], "summary": ["", ""],
                         "author": ["Jo", "Jo"], "symbols": [["XYZ"], ["XYZ"]]})
    rows = pd.DataFrame({"article_ids": [[1, 2]], "n_articles": [2], "event_time": [et("2023-02-08 16:30")],
                         "clock_start": [et("2023-02-09 09:30")]})
    full, at_p = content(rows, news, LM), content_at_publication(rows, news, LM)
    assert list(at_p.columns) == CONTENT_AT_PUBLICATION
    assert at_p["p_n_articles"].iloc[0] == 1 and at_p["p_is_reactive"].iloc[0] == 0
    assert full["is_reactive"].iloc[0] == 0.5                              # the clock-start view does see article 2


def test_overnight_study_uses_content_known_at_publication():
    from sentimove.studies.train import feature_columns
    overnight = feature_columns("overnight", "context+content")
    assert set(CONTENT_AT_PUBLICATION) <= set(overnight) and not set(CONTENT) & set(overnight) and not set(REACTION) & set(overnight)
    assert feature_columns("intraday", "all") == CONTEXT + CONTENT + REACTION


def test_relevance_filter_keeps_company_news_and_drops_filler_roundups_and_other_companies():
    from sentimove.features.relevance import classify
    news = pd.DataFrame({"headline": [
        "Nvidia Q2 Adj. EPS $2.22 Beats $2.10 Estimate",                    # names the company
        "Vision Pro To Start At $3,499",                                    # only this stock tagged
        "Here's How Much $1000 Invested In Nvidia 20 Years Ago Would Be Worth Today",
        "Top 5 Downgrades For Friday",
        "Meta Taps Former Salesforce AI Chief To Lead Enterprise AI Push",  # another company, several tags
        "Nvidia Shares Are Trading Higher After Upgrade",
    ], "symbols": [["NVDA"], ["NVDA"], ["NVDA"], ["LOW", "NVDA"], ["META", "CRM", "NVDA"], ["NVDA"]]})
    out = classify(news, "NVDA")
    assert out["relevant"].tolist() == [True, True, False, False, False, True]
    assert out.loc[5, "reactive"] and out.loc[2, "filler"] and out.loc[3, "roundup"]
    assert out["weight"].tolist() == [1, 1, 1, 0.5, 0.5, 1]


def test_all_news_aggregate_weights_tones_and_counts_every_article():
    from sentimove.studies.all_news import aggregate, mean_embeddings
    t0 = pd.Timestamp("2026-11-09 08:00", tz="UTC")
    art = pd.DataFrame({"id": [1, 2, 3], "created_at": [t0, t0 + pd.Timedelta(hours=1, minutes=30), t0],
                        "weight": [1.0, 0.5, 1.0], "single": [1.0, 0.0, 1.0], "reactive": [False, True, False],
                        "vader": [0.5, -0.5, 0.0], "lm_tone": 0.0, "lm_uncertain": 0.0, "fb_tone": [0.8, -0.4, 0.2],
                        "fb_neutral": 0.1, "has_summary": 0.0, "is_newsdesk": 0.0})
    from sentimove.features.articles import TYPE_COLUMNS
    for c in TYPE_COLUMNS:
        art[c] = 0.0
    group = np.array([0, 0, 1])
    cutoff = np.array([to_ns([t0 + pd.Timedelta(hours=2)])[0]] * 2)
    out = aggregate(art, group, 3, cutoff, "n_")
    assert out.loc[0, "n_articles"] == 2 and out.loc[2, "n_articles"] == 0          # an empty group gets zero counts
    assert np.isclose(out.loc[0, "n_fb_tone"], (0.8 * 1 + -0.4 * 0.5) / 1.5)        # weighted by relevance
    assert out.loc[0, "n_fb_tone_min"] == -0.4 and out.loc[0, "n_last_hour"] == 1 and out.loc[0, "n_reactive"] == 1
    assert np.isclose(out.loc[0, "n_hours_since_first"], 2.0)
    emb = mean_embeddings(art, group, 3, np.array([1, 2, 3]), np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], dtype=np.float16))
    assert np.allclose(emb[0].astype(float), [1 / 1.5, 0.5 / 1.5], atol=1e-3) and np.isnan(emb[2]).all()
