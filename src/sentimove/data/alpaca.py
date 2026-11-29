"""Downloads from the Alpaca market-data API: news articles and price bars.

Every request is paged, kept under the rate limit, retried when the server says "slow down",
and cached to parquet so nothing is fetched twice.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pandas as pd
import requests

NEWS_COLUMNS = ["id", "created_at", "updated_at", "headline", "summary", "author", "source", "url", "symbols"]
BAR_COLUMNS = ["symbol", "t", "o", "h", "l", "c", "v", "n", "vw"]


class AlpacaError(RuntimeError):
    """The API refused a request. Carries the HTTP status so callers can tell 'not allowed' from 'broken'."""

    def __init__(self, status: int, message: str):
        super().__init__(f"Alpaca returned {status}: {message}")
        self.status = status


def load_keys() -> tuple[str, str]:
    """Read the two API keys from the environment (filled from .env). They are never printed."""
    from dotenv import load_dotenv

    load_dotenv()
    key, secret = os.environ.get("ALPACA_KEY", "").strip(), os.environ.get("ALPACA_SECRET", "").strip()
    if not key or not secret:
        raise SystemExit("Missing Alpaca keys. Copy .env.example to .env and fill in ALPACA_KEY and ALPACA_SECRET.")
    return key, secret


class AlpacaClient:
    def __init__(self, key: str, secret: str, base_url: str, calls_per_minute: int = 180,
                 cache_dir: Path | None = None, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.min_gap = 60.0 / calls_per_minute
        self.cache_dir = cache_dir
        self.session = session or requests.Session()
        self.session.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self._last_call = 0.0
        self.calls = 0

    # ------------------------------------------------------------------ plumbing
    def _get(self, path: str, params: dict) -> dict:
        for attempt in range(6):
            wait = self.min_gap - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            self.calls += 1
            response = self.session.get(self.base_url + path, params=params, timeout=60)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            if response.status_code != 200:
                raise AlpacaError(response.status_code, response.text[:300])
            return response.json()
        raise AlpacaError(429, "still rate-limited or failing after 6 tries")

    def _cached(self, kind: str, params: dict, fetch) -> pd.DataFrame:
        if self.cache_dir is None:
            return fetch()
        tag = hashlib.sha1(repr(sorted(params.items())).encode()).hexdigest()[:16]
        path = self.cache_dir / kind / f"{tag}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch().to_parquet(path, index=False)
        return pd.read_parquet(path)  # read back so a fresh download and a cache hit have identical types

    # ------------------------------------------------------------------ news
    def news(self, symbols: list[str], start: str, end: str) -> pd.DataFrame:
        """All articles tagged with any of `symbols` between start and end (inclusive), oldest first."""
        params = {"symbols": ",".join(symbols), "start": start, "end": end, "limit": 50, "sort": "asc",
                  "include_content": "false"}

        def fetch() -> pd.DataFrame:
            rows, token = [], None
            while True:
                page = self._get("/v1beta1/news", {**params, **({"page_token": token} if token else {})})
                rows.extend(page.get("news") or [])
                token = page.get("next_page_token")
                if not token:
                    break
            frame = pd.DataFrame(rows, columns=NEWS_COLUMNS)
            for col in ("created_at", "updated_at"):
                frame[col] = pd.to_datetime(frame[col], utc=True)
            return frame.drop_duplicates("id").reset_index(drop=True)

        return self._cached("news", params, fetch)

    # ------------------------------------------------------------------ bars
    def bars(self, symbols: list[str], start: str, end: str, timeframe: str = "5Min",
             feed: str = "sip", adjustment: str = "split") -> pd.DataFrame:
        """Price bars for `symbols`. Columns: symbol, t (UTC start of bar), o, h, l, c, v, n, vw."""
        params = {"symbols": ",".join(symbols), "start": start, "end": end, "timeframe": timeframe,
                  "feed": feed, "adjustment": adjustment, "limit": 10000, "sort": "asc"}

        def fetch() -> pd.DataFrame:
            rows, token = [], None
            while True:
                page = self._get("/v2/stocks/bars", {**params, **({"page_token": token} if token else {})})
                for symbol, bars in (page.get("bars") or {}).items():
                    rows.extend({"symbol": symbol, **bar} for bar in bars)
                token = page.get("next_page_token")
                if not token:
                    break
            frame = pd.DataFrame(rows, columns=BAR_COLUMNS)
            frame["t"] = pd.to_datetime(frame["t"], utc=True)
            return frame.sort_values(["symbol", "t"]).reset_index(drop=True)

        return self._cached(f"bars_{timeframe}_{feed}", params, fetch)
