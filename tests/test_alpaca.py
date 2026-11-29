"""The Alpaca client is tested against a fake server, so no keys or network are needed."""

import pytest

from sentimove.data.alpaca import AlpacaClient, AlpacaError


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload, self.text = status, payload, str(payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.requests, self.headers = list(responses), [], {}

    def get(self, url, params=None, timeout=None):
        self.requests.append((url, dict(params)))
        return self.responses.pop(0)


def client(responses, tmp_path=None):
    return AlpacaClient("k", "s", "https://example.test", calls_per_minute=10**6, cache_dir=tmp_path,
                        session=FakeSession(responses))


def article(i, when):
    return {"id": i, "created_at": when, "updated_at": when, "headline": f"h{i}", "summary": "", "author": "a",
            "source": "benzinga", "url": None, "symbols": ["AAPL"]}


def test_news_follows_pages_and_parses_times():
    c = client([
        FakeResponse(200, {"news": [article(1, "2024-03-01T14:30:05Z")], "next_page_token": "p2"}),
        FakeResponse(200, {"news": [article(2, "2024-03-01T21:10:00Z")], "next_page_token": None}),
    ])
    news = c.news(["AAPL"], "2024-03-01", "2024-03-02")
    assert list(news["id"]) == [1, 2]
    assert str(news["created_at"].dt.tz) == "UTC"
    assert c.session.requests[1][1]["page_token"] == "p2"


def test_bars_flatten_symbols_and_sort():
    c = client([FakeResponse(200, {"bars": {
        "TSLA": [{"t": "2024-03-01T14:35:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 10, "n": 1, "vw": 1.5}],
        "AAPL": [{"t": "2024-03-01T14:30:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 10, "n": 1, "vw": 1.5}],
    }, "next_page_token": None})])
    bars = c.bars(["AAPL", "TSLA"], "2024-03-01", "2024-03-02")
    assert list(bars["symbol"]) == ["AAPL", "TSLA"]
    assert c.session.requests[0][1]["adjustment"] == "split"


def test_refusal_raises_with_status():
    c = client([FakeResponse(403, {"message": "subscription does not permit querying recent SIP data"})])
    with pytest.raises(AlpacaError) as err:
        c.bars(["AAPL"], "2024-03-01", "2024-03-02")
    assert err.value.status == 403


def test_second_request_comes_from_cache(tmp_path):
    c = client([FakeResponse(200, {"news": [article(1, "2024-03-01T14:30:05Z")], "next_page_token": None})], tmp_path)
    first = c.news(["AAPL"], "2024-03-01", "2024-03-02")
    again = c.news(["AAPL"], "2024-03-01", "2024-03-02")   # no response left: must not call the server
    assert len(c.session.requests) == 1
    assert first[["id", "created_at", "headline"]].equals(again[["id", "created_at", "headline"]])
    assert list(again["symbols"].iloc[0]) == ["AAPL"]
