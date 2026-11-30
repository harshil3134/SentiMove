"""When does the price react to news during trading hours? A minute-by-minute look with 1-minute bars.

For every relevant Benzinga article and every SEC filing published during trading hours (at least 35
minutes after the open and before the close), the stock's move minus SPY's is measured over windows around
the publication time P:
    -30..-5, -5..-1, -1..0, 0..+1, +1..+5, +5..+30 minutes
A price "at" a moment is the close of the last 1-minute bar that had fully closed by then.

Two measures per window:
  activity   median absolute move per minute (how much the price moves)
  tone AUROC how well the article's FinBERT tone lines up with the window's direction (0.50 = unrelated)
If the market reacted before the article appeared, activity and tone AUROC peak before P.
Output: outputs/timing/minute_windows.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from sentimove.data.calendar import build_calendar, to_ns
from sentimove.data.final_2026 import use_final_paths
from sentimove.data.minute_bars import MINUTE_DIR

MIN = 60 * 10**9
WINDOWS = [(-30, -5), (-5, -1), (-1, 0), (0, 1), (1, 5), (5, 30)]


def _price_at(t: np.ndarray, c: np.ndarray, moment: np.ndarray) -> np.ndarray:
    i = np.searchsorted(t, moment - MIN, side="right") - 1          # last 1-minute bar closed by `moment`
    fresh = (i >= 0) & (moment - t[np.clip(i, 0, None)] <= 10 * MIN)   # stale if no trade for 10 minutes
    return np.where(fresh, c[np.clip(i, 0, None)], np.nan)


def window_moves(ticker: str, moments: np.ndarray, market: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    bars = pd.read_parquet(MINUTE_DIR / f"{ticker}.parquet", columns=["t", "c"]).sort_values("t")
    t, c = to_ns(bars["t"]), bars["c"].to_numpy(float)
    mt, mc = to_ns(market["t"]), market["c"].to_numpy(float)
    opens, closes = to_ns(calendar["open"]), to_ns(calendar["close"])
    day = np.searchsorted(opens, moments, side="right") - 1
    ok = (day >= 0) & (moments - 35 * MIN >= opens[np.clip(day, 0, None)]) & (moments + 35 * MIN <= closes[np.clip(day, 0, None)])
    out = pd.DataFrame(index=range(len(moments)))
    for a, b in WINDOWS:
        own = _price_at(t, c, moments + b * MIN) / _price_at(t, c, moments + a * MIN) - 1
        mkt = _price_at(mt, mc, moments + b * MIN) / _price_at(mt, mc, moments + a * MIN) - 1
        out[f"{a:+d}..{b:+d}"] = np.where(ok, (own - mkt) * 100, np.nan)
    return out


def summarise(moves: pd.DataFrame, tone: pd.Series | None, label: str) -> list[dict]:
    rows = []
    for (a, b), col in zip(WINDOWS, moves.columns):
        m = moves[col].dropna()
        row = {"events": label, "window_min": col, "n": len(m), "activity_per_min": m.abs().median() / (b - a)}
        if tone is not None:
            d = pd.DataFrame({"move": moves[col], "tone": tone.to_numpy()}).dropna()
            d = d[d["move"] != 0]
            strong = d[d["tone"].abs() > 0.8]
            row["tone_auroc"] = roc_auc_score(d["move"] > 0, d["tone"]) if len(d) > 100 else np.nan
            row["tone_auroc_strong"] = roc_auc_score(strong["move"] > 0, strong["tone"]) if len(strong) > 100 else np.nan
        rows.append(row)
    return rows


def run(first: str = "2016-03-01", last: str = "2026-11-14") -> pd.DataFrame:
    use_final_paths()
    market = pd.read_parquet(MINUTE_DIR / f"{config.MARKET_SYMBOL}.parquet", columns=["t", "c"]).sort_values("t")
    calendar = build_calendar(pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet"))
    articles = pd.read_parquet(config.ALL_NEWS_DIR / "articles.parquet", columns=["ticker", "created_at", "fb_tone", "is_earnings", "reactive"])
    articles = articles[(articles["created_at"] >= pd.Timestamp(first, tz="UTC")) & (articles["created_at"] < pd.Timestamp(last, tz="UTC"))]
    filings = pd.read_parquet(config.DATA_DIR / "edgar" / "filings.parquet")
    filings = filings[(filings["accepted"] >= pd.Timestamp(first, tz="UTC")) & (filings["accepted"] < pd.Timestamp(last, tz="UTC"))]
    art_parts, fil_parts = [], []
    for ticker in sorted(articles["ticker"].unique()):
        if not (MINUTE_DIR / f"{ticker}.parquet").exists():
            continue
        a = articles[articles["ticker"] == ticker]
        art_parts.append(pd.concat([a.reset_index(drop=True), window_moves(ticker, to_ns(a["created_at"]), market, calendar)], axis=1))
        f = filings[filings["ticker"] == ticker]
        if len(f):
            fil_parts.append(pd.concat([f.reset_index(drop=True), window_moves(ticker, to_ns(f["accepted"]), market, calendar)], axis=1))
    A = pd.concat(art_parts, ignore_index=True)
    F = pd.concat(fil_parts, ignore_index=True)
    cols = [f"{a:+d}..{b:+d}" for a, b in WINDOWS]
    A, F = A.dropna(subset=cols), F.dropna(subset=cols)
    rows = summarise(A[cols], A["fb_tone"], "Benzinga articles, all")
    rows += summarise(A.loc[~A["reactive"], cols], A.loc[~A["reactive"], "fb_tone"], "Benzinga articles, no reaction articles")
    rows += summarise(A.loc[A["is_earnings"] == 1, cols], A.loc[A["is_earnings"] == 1, "fb_tone"], "Benzinga articles, earnings")
    rows += summarise(F[cols], None, "SEC filings, all")
    material = F["items"].fillna("").str.contains(r"2\.02|5\.02|1\.01|2\.01|8\.01")
    rows += summarise(F.loc[material, cols], None, "SEC filings, results / exec change / deals / other events")
    table = pd.DataFrame(rows)
    out = config.OUTPUT_DIR / "timing"
    out.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(out / "minute_windows.csv", index=False)
    return table


OFFSETS = np.arange(-30, 31)                       # minutes relative to publication


def paths(ticker: str, moments: np.ndarray, market: pd.DataFrame, calendar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per event: the stock's move minus SPY's (in %) from publication to each minute offset (0 at publication),
    and the 1-minute move minus SPY's at each offset. Rows whose window leaves the session are NaN."""
    bars = pd.read_parquet(MINUTE_DIR / f"{ticker}.parquet", columns=["t", "c"]).sort_values("t")
    t, c = to_ns(bars["t"]), bars["c"].to_numpy(float)
    mt, mc = to_ns(market["t"]), market["c"].to_numpy(float)
    opens, closes = to_ns(calendar["open"]), to_ns(calendar["close"])
    day = np.searchsorted(opens, moments, side="right") - 1
    ok = (day >= 0) & (moments - 35 * MIN >= opens[np.clip(day, 0, None)]) & (moments + 35 * MIN <= closes[np.clip(day, 0, None)])
    grid = moments[:, None] + OFFSETS[None, :] * MIN
    own = _price_at(t, c, grid.ravel()).reshape(grid.shape)
    mkt = _price_at(mt, mc, grid.ravel()).reshape(grid.shape)
    zero = np.flatnonzero(OFFSETS == 0)[0]
    cum = ((own / own[:, [zero]]) - (mkt / mkt[:, [zero]])) * 100
    step = np.full_like(cum, np.nan)
    step[:, 1:] = ((own[:, 1:] / own[:, :-1]) - (mkt[:, 1:] / mkt[:, :-1])) * 100
    cum[~ok], step[~ok] = np.nan, np.nan
    return cum, step


def reaction_paths(first: str = "2016-03-01", last: str = "2026-11-14") -> pd.DataFrame:
    """Average path around publication for strongly positive, strongly negative and neutral headlines,
    and the median absolute 1-minute move at each offset (articles and SEC filings).
    Writes outputs/timing/minute_paths.csv."""
    use_final_paths()
    market = pd.read_parquet(MINUTE_DIR / f"{config.MARKET_SYMBOL}.parquet", columns=["t", "c"]).sort_values("t")
    calendar = build_calendar(pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet"))
    articles = pd.read_parquet(config.ALL_NEWS_DIR / "articles.parquet", columns=["ticker", "created_at", "fb_tone"])
    articles = articles[(articles["created_at"] >= pd.Timestamp(first, tz="UTC")) & (articles["created_at"] < pd.Timestamp(last, tz="UTC"))]
    filings = pd.read_parquet(config.DATA_DIR / "edgar" / "filings.parquet")
    filings = filings[(filings["accepted"] >= pd.Timestamp(first, tz="UTC")) & (filings["accepted"] < pd.Timestamp(last, tz="UTC"))]
    cums, steps, tones, f_steps = [], [], [], []
    for ticker in sorted(articles["ticker"].unique()):
        a = articles[articles["ticker"] == ticker]
        cum, step = paths(ticker, to_ns(a["created_at"]), market, calendar)
        cums.append(cum), steps.append(step), tones.append(a["fb_tone"].to_numpy())
        f = filings[filings["ticker"] == ticker]
        if len(f):
            f_steps.append(paths(ticker, to_ns(f["accepted"]), market, calendar)[1])
    cum, step, tone = np.concatenate(cums), np.concatenate(steps), np.concatenate(tones)
    keep = ~np.isnan(cum).any(axis=1) & ~np.isnan(tone)
    cum, step, tone = cum[keep], step[keep], tone[keep]
    f_step = np.concatenate(f_steps)
    f_step = f_step[~np.isnan(f_step[:, 1:]).any(axis=1)]
    out = pd.DataFrame({"minute": OFFSETS})
    for name, mask in [("positive", tone > 0.8), ("negative", tone < -0.8), ("neutral", np.abs(tone) <= 0.3)]:
        part = cum[mask]
        out[f"{name}_mean"] = part.mean(axis=0)
        out[f"{name}_se"] = part.std(axis=0, ddof=1) / np.sqrt(len(part))
        out[f"{name}_n"] = len(part)
    out["articles_abs_step_median"] = np.nanmedian(np.abs(step), axis=0)
    out["filings_abs_step_median"] = np.nanmedian(np.abs(f_step), axis=0)
    out["filings_n"] = len(f_step)
    (config.OUTPUT_DIR / "timing").mkdir(parents=True, exist_ok=True)
    out.round(5).to_csv(config.OUTPUT_DIR / "timing" / "minute_paths.csv", index=False)
    return out
