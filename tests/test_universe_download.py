import pandas as pd

from sentimove.data.download import year_chunks
from sentimove.data.universe import pick_tickers


def test_pick_tickers_order_include_exclude(tmp_path):
    csv = tmp_path / "rank.csv"
    pd.DataFrame({"ticker": ["A", "B", "C", "D"], "market_cap": [1, 4, 3, 2]}).to_csv(csv, index=False)
    assert pick_tickers(csv, 3, include=["Z", "C"], exclude=["B"]) == ["Z", "C", "D"]


def test_year_chunks_cover_range_without_overlap():
    chunks = year_chunks("2016-03-01", "2018-06-30")
    assert chunks[0] == ("2016-03-01", "2016-12-31T23:59:59Z")
    assert chunks[1] == ("2017-01-01", "2017-12-31T23:59:59Z")
    assert chunks[-1] == ("2018-01-01", "2018-06-30T23:59:59Z")
