"""Company filings from SEC EDGAR, timestamped to the second: a faster, official source of company news.

Why: during trading hours, Benzinga headlines line up with the price move BEFORE they were published
(studies/all_news.timing_check), so Benzinga often reports an event after the market has reacted. Material
company events must be filed with the SEC on a current report, and the filing's acceptance time is
recorded to the second:
  8-K   US companies: results (item 2.02), executive changes (5.02), deals (1.01, 2.01), guidance (7.01), ...
  6-K   foreign companies (ASML, TSM, BIDU): reports of material news filed at home
For earnings, the 8-K is usually accepted within minutes of the press release.

Uses the free EDGAR APIs (www.sec.gov/files/company_tickers.json and data.sec.gov/submissions). The SEC asks
automated clients to identify themselves with a contact email (SEC_CONTACT_EMAIL in .env) and to stay
under 10 requests a second. Every answer is cached in data/edgar/, so nothing is fetched twice.
Output: data/edgar/filings.parquet, one row per filing.
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd
import requests

import config

EDGAR_DIR = config.DATA_DIR / "edgar"
FORMS = ("8-K", "8-K/A", "6-K")
MIN_GAP = 0.15                                  # seconds between requests (SEC limit: 10 a second)


def _session() -> requests.Session:
    from dotenv import load_dotenv

    load_dotenv()
    email = os.environ.get("SEC_CONTACT_EMAIL", "").strip()
    if not email:
        raise SystemExit("Set SEC_CONTACT_EMAIL in .env (the SEC requires a contact email for automated requests)")
    s = requests.Session()
    s.headers.update({"User-Agent": f"SentiMove research {email}", "Accept-Encoding": "gzip, deflate"})
    return s


_last = [0.0]


def _get_json(session: requests.Session, url: str, cache: str) -> dict:
    path = EDGAR_DIR / "cache" / cache
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(5):
        wait = MIN_GAP - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
        r = session.get(url, timeout=60)
        if r.status_code in (429, 503):
            time.sleep(2 ** attempt * 5)
            continue
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
        return r.json()
    raise RuntimeError(f"EDGAR kept refusing {url}")


def ciks(session, tickers: list[str]) -> dict[str, int]:
    table = _get_json(session, "https://www.sec.gov/files/company_tickers.json", "company_tickers.json")
    by_ticker = {row["ticker"].upper(): int(row["cik_str"]) for row in table.values()}
    alias = {"GOOG": ["GOOG", "GOOGL"]}
    return {t: next((by_ticker[a] for a in alias.get(t, [t]) if a in by_ticker), None) for t in tickers}


def _rows(block: dict) -> pd.DataFrame:
    keep = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items", "primaryDocument", "primaryDocDescription"]
    return pd.DataFrame({k: block.get(k, [None] * len(block["form"])) for k in keep})


def filings(session, ticker: str, cik: int) -> pd.DataFrame:
    """Every filing of the company (recent block plus the older pages), current reports only."""
    main = _get_json(session, f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"CIK{cik:010d}.json")
    parts = [_rows(main["filings"]["recent"])]
    for f in main["filings"].get("files", []):
        older = _get_json(session, f"https://data.sec.gov/submissions/{f['name']}", f["name"])
        parts.append(_rows(older))
    table = pd.concat(parts, ignore_index=True)
    table = table[table["form"].isin(FORMS)].copy()
    table.insert(0, "ticker", ticker)
    table.insert(1, "cik", cik)
    return table


def run() -> pd.DataFrame:
    """Download the current reports of the study's stocks since STUDY_START into data/edgar/filings.parquet."""
    session = _session()
    tickers = sorted(p.stem for p in (config.DATA_DIR / "news").glob("*.parquet"))
    mapping = ciks(session, tickers)
    missing = [t for t, c in mapping.items() if c is None]
    if missing:
        print(f"  no CIK found for {missing}", flush=True)
    parts = [filings(session, t, c) for t, c in mapping.items() if c is not None]
    table = pd.concat(parts, ignore_index=True)
    # acceptanceDateTime is UTC (checked: Apple's 4:30 pm ET earnings 8-Ks read 20:30Z in summer, 21:30Z in winter)
    table["accepted"] = pd.to_datetime(table["acceptanceDateTime"], utc=True)
    table = table[table["accepted"] >= pd.Timestamp(config.STUDY_START, tz="UTC")].sort_values(["ticker", "accepted"])
    EDGAR_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(EDGAR_DIR / "filings.parquet", index=False)
    print(f"  {len(table):,} current reports for {table['ticker'].nunique()} stocks -> {EDGAR_DIR / 'filings.parquet'}", flush=True)
    return table


def benzinga_lag(articles: pd.DataFrame, filings: pd.DataFrame | None = None) -> pd.DataFrame:
    """For each filing: minutes from the SEC acceptance time to the first relevant Benzinga article on the same
    stock (starting one hour before the filing; NaN if none within a day). Negative = Benzinga first.
    `articles` = the all-news article table (ticker, created_at). Writes outputs/timing/benzinga_lag_any_article.csv (studies/timing.edgar_lag matches the same event instead)."""
    import numpy as np
    f = (filings if filings is not None else pd.read_parquet(EDGAR_DIR / "filings.parquet")).reset_index(drop=True)
    lags = np.full(len(f), np.nan)
    for tk, g in f.groupby("ticker"):
        t = np.sort(articles.loc[articles["ticker"] == tk, "created_at"].dt.as_unit("ns").astype("int64").to_numpy())
        if not len(t):
            continue
        acc = g["accepted"].dt.as_unit("ns").astype("int64").to_numpy()
        i = np.searchsorted(t, acc - 3600 * 10**9)
        first = np.where(i < len(t), t[np.clip(i, 0, len(t) - 1)], np.nan)
        lag = (first - acc) / 60e9
        lag[lag > 24 * 60] = np.nan
        lags[g.index] = lag
    f["lag_min"] = lags
    items = f["items"].fillna("")
    f["kind"] = np.select([items.str.contains("2.02"), items.str.contains("5.02"), items.str.contains("7.01")],
                          ["earnings (2.02)", "executive change (5.02)", "guidance / presentation (7.01)"], "other")
    local = f["accepted"].dt.tz_convert("America/New_York")
    hm = local.dt.hour * 100 + local.dt.minute
    f["when"] = np.select([hm < 930, hm < 1600], ["before the open", "during trading"], "after the close")

    def summary(g):
        lag = g["lag_min"]
        return pd.Series({"filings": len(g), "benzinga_first": (lag < 0).mean(), "within_1_min": ((lag >= 0) & (lag <= 1)).mean(),
                          "1_to_15_min_later": ((lag > 1) & (lag <= 15)).mean(), "over_15_min_later": (lag > 15).mean(),
                          "no_article_within_a_day": lag.isna().mean(), "median_lag_min": lag.median()})
    table = pd.concat([f.groupby("kind").apply(summary, include_groups=False).assign(group="type"),
                       f.groupby("when").apply(summary, include_groups=False).assign(group="time of filing")])
    out = config.OUTPUT_DIR / "timing"
    out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(out / "benzinga_lag_any_article.csv")
    return table
