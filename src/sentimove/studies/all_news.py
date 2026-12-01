"""Study 4: the all-news design. Every prediction reads every relevant article known at that moment.

Why: in studies 2-3 an overnight event was anchored on its FIRST article after the close, and the model
only read that one headline, while the target (the move to the open) also held the reaction to every
later headline. For large moves the median event had 3 articles and the model saw 1 in 100% of cases
(the Nvidia affair, ouster and reinstatement headlines all came after the article the model read). And
about 28% of the headlines read were not about the company (features/relevance.py now filters them).

Two designs, both built on the 2016-2026 copy of the data (data/final_2026/):

  overnight   one row per stock per trading morning that had relevant news since the previous close.
              Snapshot at config.SNAPSHOT_TIME (9:00 ET): all relevant articles since the close.
              Target A ("forecast"): the move from the last price known at 9:00 to the 9:30 open.
                       Honest and tradeable; pre-market trading has already absorbed part of the news.
              Target B ("explain"): the move from the previous close to the open, with features from
                       the close only plus the news. Not a forecast (the news arrives during the move);
                       it measures how much of the overnight move the news explains (Boudoukh et al. 2019).
  intraday    one row per 5-minute clock start that has relevant articles during trading hours. News
              features cover this burst and every relevant article since the previous close (the day so
              far). Target: the 60-minute move from the clock start; `clean` marks rows with no further
              news on that stock inside the window (another news burst would mix two reactions).

Each target exists in three versions: minus SPY ("excess", as before), minus beta x SPY ("beta", the
standard event-study adjustment; beta from the previous config.BETA_DAYS days), and raw ("raw").
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config
from sentimove.data.calendar import ET, build_calendar, clock_start, to_ns
from sentimove.data.final_2026 import FINAL_START, use_final_paths
from sentimove.evaluation.splits import holdout_split, walk_forward
from sentimove.events.targets import add_targets, regular_bars
from sentimove.features.articles import TYPE_COLUMNS
from sentimove.features.build import overnight_target, price_context
from sentimove.features.embeddings import load_all
from sentimove.features.market import MARKET, market_features
from sentimove.models import load
from sentimove.models.base import predict
from sentimove.studies.news_value import ranking, score
from sentimove.studies.train import fit_best

HOUR_NS = 3600 * 10**9
MEAN_COLS = ["vader", "lm_tone", "lm_uncertain", "fb_tone", "fb_neutral", "has_summary", "is_newsdesk"]
PRICE = ["pre_ret_5", "pre_ret_30", "pre_ret_60", "since_open", "since_prev_close", "vol_20d", "rel_volume"]
MKT = ["mkt_pre_ret_30", "mkt_since_prev_close"]
EMB = [f"emb_{i:02d}" for i in range(config.NV_PCA)]


# ------------------------------------------------------------------ news aggregates
def aggregate(art: pd.DataFrame, group: np.ndarray, n_groups: int, cutoff: np.ndarray, prefix: str) -> pd.DataFrame:
    """News features per group from the articles in it: counts, weighted average tones, extremes, types."""
    art = art.assign(_g=group)
    g = art.groupby("_g")
    w = art["weight"]
    out = pd.DataFrame(index=range(n_groups))
    out[f"{prefix}articles"] = g.size()
    out[f"{prefix}weighted"] = g["weight"].sum()
    out[f"{prefix}single"] = g["single"].sum()
    out[f"{prefix}reactive"] = g["reactive"].sum()
    last_hour = to_ns(art["created_at"]) > cutoff[group] - HOUR_NS
    out[f"{prefix}last_hour"] = pd.Series(last_hour, index=art.index).groupby(art["_g"]).sum()
    first = g["created_at"].min()
    out[f"{prefix}hours_since_first"] = pd.Series((cutoff[first.index.to_numpy()] - to_ns(first)) / HOUR_NS, index=first.index)
    for col in MEAN_COLS:
        filled = art[col].fillna(0.0)
        have = art[col].notna() * w
        out[f"{prefix}{col}"] = (filled * have).groupby(art["_g"]).sum() / have.groupby(art["_g"]).sum().replace(0, np.nan)
    out[f"{prefix}fb_tone_min"] = g["fb_tone"].min()
    out[f"{prefix}fb_tone_max"] = g["fb_tone"].max()
    out[f"{prefix}vader_min"] = g["vader"].min()
    out[f"{prefix}vader_max"] = g["vader"].max()
    for col in TYPE_COLUMNS:
        out[f"{prefix}{col}"] = g[col].max()
    counts = [f"{prefix}{c}" for c in ("articles", "weighted", "single", "reactive", "last_hour")]
    out[counts] = out[counts].fillna(0.0)
    return out


def news_columns(prefix: str) -> list[str]:
    base = ["articles", "weighted", "single", "reactive", "last_hour", "hours_since_first", *MEAN_COLS,
            "fb_tone_min", "fb_tone_max", "vader_min", "vader_max", *TYPE_COLUMNS]
    return [f"{prefix}{c}" for c in base]


def mean_embeddings(art: pd.DataFrame, group: np.ndarray, n_groups: int, ids: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """Weighted average FinBERT embedding of each group's articles (NaN where none is embedded)."""
    where = pd.Series(np.arange(len(ids)), index=ids)
    where = where[~where.index.duplicated(keep="last")]
    ok = art["id"].isin(where.index).to_numpy()
    rows, w = group[ok], art["weight"].to_numpy()[ok]
    out = np.zeros((n_groups, emb.shape[1]), dtype=np.float32)
    np.add.at(out, rows, emb[where[art["id"].to_numpy()[ok]].to_numpy()].astype(np.float32) * w[:, None])
    total = np.bincount(rows, weights=w, minlength=n_groups)
    out[total == 0] = np.nan
    return (out / np.maximum(total, 1e-9)[:, None]).astype(np.float16)


def betas(bars: pd.DataFrame, market: pd.DataFrame, calendar: pd.DataFrame) -> np.ndarray:
    """Each calendar day's beta of the stock's daily return to SPY's, from the previous BETA_DAYS days only."""
    def closes(b):
        r = regular_bars(b, calendar)
        return r.groupby(r["t"].dt.tz_convert(ET).dt.date)["c"].last().reindex(calendar["date"])
    s, m = closes(bars).pct_change(fill_method=None), closes(market).pct_change(fill_method=None)
    cov = s.rolling(config.BETA_DAYS, min_periods=60).cov(m)
    var = m.rolling(config.BETA_DAYS, min_periods=60).var()
    return (cov / var).shift(1).clip(-1, 4).to_numpy()


def three_targets(frame: pd.DataFrame, own: str, mkt: str, beta: np.ndarray, name: str) -> pd.DataFrame:
    return pd.DataFrame({f"{name}_excess": frame[own] - frame[mkt], f"{name}_beta": frame[own] - beta * frame[mkt],
                         f"{name}_raw": frame[own]})


# ------------------------------------------------------------------ the two tables
def build(exclude_reactive: bool = False) -> None:
    """Build the overnight and intraday tables (and their mean embeddings) into config.ALL_NEWS_DIR.
    exclude_reactive=True leaves out articles that report a price move already made ("shares slide after
    hours"): a robustness check, since their tone gives away the move the explain design measures.
    Those tables are saved with the suffix "_noreact"."""
    use_final_paths()
    articles = pd.read_parquet(config.ALL_NEWS_DIR / "articles.parquet")
    if exclude_reactive:
        articles = articles[~articles["reactive"]].reset_index(drop=True)
    suffix = "_noreact" if exclude_reactive else ""
    market = pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet").sort_values("t")
    calendar = build_calendar(market)
    market_regular = regular_bars(market, calendar)
    opens, closes = to_ns(calendar["open"]), to_ns(calendar["close"])
    hh, mm = map(int, config.SNAPSHOT_TIME.split(":"))
    cutoffs = to_ns((pd.to_datetime(calendar["date"].astype(str)) + pd.Timedelta(hours=hh, minutes=mm)).dt.tz_localize(ET))
    ids, emb = load_all()
    night_parts, night_emb, day_parts, day_emb = [], [], [], []
    for i, (ticker, art) in enumerate(articles.groupby("ticker")):
        art = art.reset_index(drop=True)
        bars = pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet").sort_values("t")
        regular = regular_bars(bars, calendar)
        beta = betas(bars, market, calendar)
        t = to_ns(art["created_at"])

        # overnight: articles after the previous close and by 9:00 of day k
        k = np.searchsorted(cutoffs, t, side="left")
        ok = (k >= 1) & (k < len(cutoffs)) & (t > closes[np.clip(k - 1, 0, None)])
        if ok.any():
            a, kk = art[ok].reset_index(drop=True), k[ok]
            days, group = np.unique(kk, return_inverse=True)
            rows = pd.DataFrame({"ticker": ticker, "day": days, "clock_start": pd.to_datetime(opens[days], utc=True),
                                 "event_time": pd.to_datetime(cutoffs[days], utc=True), "prev_close": pd.to_datetime(closes[days - 1], utc=True)})
            news = aggregate(a, group, len(days), cutoffs[days], "n_")
            at9 = price_context(opens[days], cutoffs[days], bars, regular, calendar)[PRICE]
            at9_m = price_context(opens[days], cutoffs[days], market, market_regular, calendar, prefix="mkt_")[MKT]
            atc = price_context(opens[days], closes[days - 1], bars, regular, calendar)[PRICE].add_prefix("c_")
            atc_m = price_context(opens[days], closes[days - 1], market, market_regular, calendar, prefix="mkt_")[MKT].add_prefix("c_")
            tA = overnight_target(opens[days], cutoffs[days], bars, regular, market, market_regular)
            tB = overnight_target(opens[days], closes[days - 1], bars, regular, market, market_regular)
            rows["weekday"] = pd.DatetimeIndex(rows["clock_start"]).tz_convert(ET).day_of_week
            rows["days_closed"] = (opens[days] - closes[days - 1]) / (24 * HOUR_NS)
            rows["half_day"] = calendar["half_day"].to_numpy()[days - 1].astype(float)
            rows["beta"] = beta[days]
            night_parts.append(pd.concat([rows, news, at9, at9_m, atc, atc_m,
                                          three_targets(tA, "to_open", "to_open_mkt", beta[days], "A"),
                                          three_targets(tB, "to_open", "to_open_mkt", beta[days], "B")], axis=1))
            night_emb.append(mean_embeddings(a, group, len(days), ids, emb))

        # intraday: relevant articles during trading hours, one row per clock start
        cs = clock_start(art["created_at"], calendar)
        reg = (cs["session"] == "regular").to_numpy()
        if reg.any():
            starts = to_ns(cs.loc[reg, "clock_start"])
            ustarts, burst = np.unique(starts, return_inverse=True)
            a_reg = art[reg].reset_index(drop=True)
            last_pub = pd.Series(t[reg]).groupby(burst).max().to_numpy()
            rows = pd.DataFrame({"ticker": ticker, "clock_start": pd.to_datetime(ustarts, utc=True),
                                 "event_time": pd.to_datetime(last_pub, utc=True), "session": "regular"})
            news_burst = aggregate(a_reg, burst, len(ustarts), ustarts, "b_")
            # the day so far: every relevant article since the previous close, up to this clock start
            day_of = np.searchsorted(opens, ustarts, side="right") - 1
            since = closes[np.clip(day_of - 1, 0, None)]
            lo = np.searchsorted(t, since, side="right")
            hi = np.maximum(np.searchsorted(t, ustarts, side="right"), lo)     # first trading day: no previous close
            rep = np.repeat(np.arange(len(ustarts)), hi - lo)
            idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(rep) else np.array([], int)
            day_art = art.iloc[idx].reset_index(drop=True)
            news_day = aggregate(day_art, rep, len(ustarts), ustarts, "d_")
            ctx = price_context(ustarts, last_pub, bars, regular, calendar)
            ctx_m = price_context(ustarts, last_pub, market, market_regular, calendar, prefix="mkt_")[MKT]
            tg = add_targets(rows[["clock_start"]].assign(event_time=rows["event_time"]), regular, market_regular, calendar, config.MAIN_WINDOW_MINUTES)
            nxt = np.r_[ustarts[1:], np.iinfo("int64").max]
            rows["clean"] = nxt >= ustarts + config.MAIN_WINDOW_MINUTES * 60 * 10**9
            local = pd.DatetimeIndex(rows["clock_start"]).tz_convert(ET)
            rows["minutes_since_open"] = (ustarts - opens[day_of]) / (60 * 10**9)
            rows["weekday"] = local.day_of_week
            rows["beta"] = beta[day_of]
            day_parts.append(pd.concat([rows, news_burst, news_day, ctx[PRICE + ["react_ret", "react_volume"]], ctx_m,
                                        three_targets(tg, "ret_60", "mkt_60", beta[day_of], "I")], axis=1))
            day_emb.append(mean_embeddings(day_art, rep, len(ustarts), ids, emb))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1} tickers", flush=True)
    for name, parts, embs in [("overnight", night_parts, night_emb), ("intraday", day_parts, day_emb)]:
        table = pd.concat(parts, ignore_index=True)
        table.to_parquet(config.ALL_NEWS_DIR / f"{name}{suffix}.parquet", index=False)
        np.save(config.ALL_NEWS_DIR / f"{name}{suffix}_emb.npy", np.concatenate(embs))
        print(f"  {name}{suffix}: {len(table):,} rows -> {config.ALL_NEWS_DIR / name}{suffix}.parquet", flush=True)


# ------------------------------------------------------------------ studies
TIMING = {"overnight": ["weekday", "days_closed", "half_day", "beta"], "intraday": ["minutes_since_open", "weekday", "beta"]}
DESIGNS = {
    # design: (table, target prefix, price columns, news columns)
    "forecast": ("overnight", "A", PRICE + MKT, news_columns("n_")),
    "explain": ("overnight", "B", [f"c_{c}" for c in PRICE + MKT], news_columns("n_")),
    "intraday": ("intraday", "I", PRICE + MKT, news_columns("b_") + news_columns("d_")),
}
COMPARE = [("news", "price+news", "price"), ("news+embeddings", "price+news+emb", "price"),
           ("embeddings over news", "price+news+emb", "price+news")]


def load_design(design: str, target: str, before: str, suffix: str = "") -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Rows of one design with a target, clock start before `before`, plus their mean embeddings and feature sets."""
    table_name, prefix, price, news = DESIGNS[design]
    table = pd.read_parquet(config.ALL_NEWS_DIR / f"{table_name}{suffix}.parquet")
    emb = np.load(config.ALL_NEWS_DIR / f"{table_name}{suffix}_emb.npy")
    signed = table[f"{prefix}_{target}"]
    keep = signed.notna().to_numpy() & (table["clock_start"] < pd.Timestamp(before, tz="UTC")).to_numpy()
    table, emb = table[keep].reset_index(drop=True), emb[keep]
    table["excess_to_open"] = table[f"{prefix}_{target}"]           # the column ranking() reads: the signed move
    table["direction"] = (table["excess_to_open"] > 0).astype(float)
    table["magnitude"] = table["excess_to_open"].abs()
    table["row"] = table.index
    if table_name == "overnight":                                    # daily market features, known at P
        table = pd.concat([table, market_features(table)], axis=1)
        price = price + MARKET
    base = TIMING[table_name] + price
    sets = {"price": base, "price+news": base + news, "price+news+emb": base + news + EMB}
    return table, emb, sets


def embed_fold(table: pd.DataFrame, emb: np.ndarray, train_idx, test_idx, n: int = config.NV_PCA):
    """Train and test rows of one fold with the mean headline embedding squeezed to `n` numbers
    (columns emb_00 ...). The PCA is fitted on this fold's training rows only."""
    both = np.concatenate([train_idx, test_idx])
    fit = emb[train_idx].astype(np.float32)
    pca = PCA(n_components=n, random_state=config.SEED).fit(fit[~np.isnan(fit).any(axis=1)])
    part = table.loc[both].copy()
    e = emb[both].astype(np.float32)
    ok = ~np.isnan(e).any(axis=1)
    squeezed = np.full((len(both), n), np.nan)
    squeezed[ok] = pca.transform(e[ok])
    part[[f"emb_{i:02d}" for i in range(n)]] = squeezed
    return part.loc[train_idx], part.loc[test_idx]


def run_design(design: str, target: str, mode: str, models: list[str], set_names: list[str] | None = None,
               suffix: str = "") -> pd.DataFrame:
    """Forecasts for one design and target. mode "dev" = walk-forward 2020-2023; "holdout" = train before 2024,
    test 2024-2025; "final_2026" = train before 2026, test 2026."""
    use_final_paths()
    # dev: only years before the 2024 holdout; holdout: train before 2024, test 2024-2025; final_2026: test 2026
    before, test_from = {"dev": ("2024-01-01", None), "holdout": (FINAL_START, "2024-01-01"),
                         "final_2026": ("2100-01-01", FINAL_START)}[mode]
    table, emb, sets = load_design(design, target, before, suffix)
    sets = {k: v for k, v in sets.items() if set_names is None or k in set_names}
    plan = walk_forward(table, config.TEST_YEARS) if mode == "dev" else holdout_split(table, test_from)
    preds = []
    for year, train_idx, test_idx in plan:
        train, test = embed_fold(table, emb, train_idx, test_idx)
        threshold = np.percentile(train["magnitude"], config.NV_LARGE_PCT)
        large_train = train.assign(direction=(train["magnitude"] > threshold).astype(float))
        large_test = (test["magnitude"] > threshold).astype(float).to_numpy()
        keep = test[["row", "ticker", "clock_start", "direction", "magnitude", "excess_to_open"]].assign(year=year)
        if "clean" in test:
            keep["clean"] = test["clean"].to_numpy()
        for name in models:
            module = load(name)
            for set_name, columns in sets.items():
                for task, data, label in [("direction", train, None), ("size", train, None), ("large", large_train, large_test)]:
                    kind = "size" if task == "size" else "direction"
                    model, _ = fit_best(module, kind, data, columns, config.TUNE_FRACTION, config.SEED)
                    preds.append(keep.assign(task=task, model=name, features=set_name, predicted=predict(model, kind, test[columns]),
                                             label=test["direction"].to_numpy() if label is None else label))
            print(f"    {design}/{target} {year} {name} done (train={len(train):,}, test={len(test):,})", flush=True)
    return pd.concat(preds, ignore_index=True)


def run(mode: str = "dev") -> None:
    """All designs: the main target (minus SPY) with every model and feature set; the beta-adjusted and raw
    targets with LightGBM, price vs everything. Writes outputs/all_news_<mode>/."""
    out = config.OUTPUT_DIR / f"all_news_{mode}"
    marker = out / "DONE"
    if mode != "dev" and marker.exists():
        raise SystemExit(f"This test was already run ({marker.read_text().strip()}); read the results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    metrics, comparisons, ranks = [], [], []
    plan = [(d, "excess", config.NV_MODELS, None, "") for d in DESIGNS]
    plan += [(d, t, ["lightgbm"], ["price", "price+news+emb"], "") for d in DESIGNS for t in ("beta", "raw")]
    plan += [("explain", "excess", ["lightgbm"], ["price", "price+news+emb"], "_noreact")]   # robustness: no "shares slide" articles
    for design, target, models, set_names, suffix in plan:
        preds = run_design(design, target, mode, models, set_names, suffix)
        groups = [("all", preds)]
        if design == "intraday":
            groups.append(("clean", preds[preds["clean"]]))
        for subset, part in groups:
            m, c = score(part, COMPARE)
            tag = {"design": design + (" (no reaction articles)" if suffix else ""), "target": target, "rows": subset}
            metrics.append(m.assign(**tag))
            comparisons.append(c.assign(**tag))
            if design != "intraday":
                ranks.append(ranking(part).assign(**tag))
        pd.concat(metrics).to_csv(out / "metrics.csv", index=False)
        pd.concat(comparisons).to_csv(out / "comparisons.csv", index=False)
        if ranks:
            pd.concat(ranks).to_csv(out / "ranking.csv", index=False)
    if mode != "dev":
        marker.write_text(f"run on {pd.Timestamp.now():%Y-%m-%d %H:%M}\n")
    c = pd.concat(comparisons)
    print(c[c["rows"] == "all"][["design", "target", "task", "model", "comparison", "gain_pct", "p_holm", "real"]].round(3).to_string(index=False))


def timing_check(first: str = "2020-01-01", last: str = "2024-01-01") -> pd.DataFrame:
    """During trading hours: how well the tone of a news burst lines up with the stock's move in windows
    before and after publication (AUROC; 0.50 = unrelated). Development years only.
    Part B (timing analysis). Writes outputs/timing/tone_windows_5min.csv."""
    from sklearn.metrics import roc_auc_score
    use_final_paths()
    table = pd.read_parquet(config.ALL_NEWS_DIR / "intraday.parquet")
    table = table[(table["clock_start"] >= pd.Timestamp(first, tz="UTC")) & (table["clock_start"] < pd.Timestamp(last, tz="UTC"))
                  & table["b_fb_tone"].notna()]
    rows = []
    for col, label in [("pre_ret_30", "30 minutes before publication"), ("pre_ret_5", "5 minutes before publication"),
                       ("react_ret", "publication to the next 5-minute bar"), ("I_excess", "the next 60 minutes (vs the market)")]:
        d = table.dropna(subset=[col])
        d = d[d[col] != 0]
        strong = d[d["b_fb_tone"].abs() > 0.8]
        rows.append({"window": label, "events": len(d), "auroc_all": roc_auc_score(d[col] > 0, d["b_fb_tone"]),
                     "auroc_strong_tone": roc_auc_score(strong[col] > 0, strong["b_fb_tone"])})
    out = pd.DataFrame(rows)
    (config.OUTPUT_DIR / "timing").mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(config.OUTPUT_DIR / "timing" / "tone_windows_5min.csv", index=False)
    return out


# ------------------------------------------------------------------ intraday "explain": the window around publication
WINDOW_MINUTES = 30
WIN_PRICE = [f"w_{c}" for c in PRICE + MKT]


def build_window(suffix: str = "") -> None:
    """Intraday rows with the move from WINDOW_MINUTES before publication P to WINDOW_MINUTES after it,
    split into before (P-30 -> P) and after (P -> P+30), each minus SPY over the same window. Price features
    are taken at P-30 (nothing inside the window). Like the overnight explain design, this measures how much
    of the move around the news the news accounts for; it is not a forecast. Saved as intraday_window{suffix}."""
    use_final_paths()
    table = pd.read_parquet(config.ALL_NEWS_DIR / f"intraday{suffix}.parquet")
    market = pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet").sort_values("t")
    calendar = build_calendar(market)
    market_regular = regular_bars(market, calendar)
    opens, closes = to_ns(calendar["open"]), to_ns(calendar["close"])
    from sentimove.features.build import _price_at
    span = WINDOW_MINUTES * 60 * 10**9

    def prices(bars, moments):
        return _price_at(to_ns(bars["t"]), bars["c"].to_numpy(float), moments)

    mkt_regular = market_regular
    parts = []
    for ticker, rows in table.groupby("ticker", sort=False):
        bars = regular_bars(pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet"), calendar)
        p = to_ns(rows["event_time"])
        day = np.searchsorted(opens, p, side="right") - 1
        inside = (day >= 0) & (p - span >= opens[np.clip(day, 0, None)]) & (p + span <= closes[np.clip(day, 0, None)])
        before, at, after = prices(bars, p - span), prices(bars, p), prices(bars, p + span)
        m_before, m_at, m_after = prices(mkt_regular, p - span), prices(mkt_regular, p), prices(mkt_regular, p + span)
        out = pd.DataFrame(index=rows.index)
        for name, a, b, ma, mb in [("X", before, after, m_before, m_after), ("Xpre", before, at, m_before, m_at), ("Xpost", at, after, m_at, m_after)]:
            own, mkt = (b / a - 1) * 100, (mb / ma - 1) * 100
            beta = rows["beta"].to_numpy()
            out[f"{name}_excess"] = np.where(inside, own - mkt, np.nan)
            out[f"{name}_beta"] = np.where(inside, own - beta * mkt, np.nan)
            out[f"{name}_raw"] = np.where(inside, own, np.nan)
        ctx = price_context(p, p - span, pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet").sort_values("t"), bars, calendar)[PRICE]
        ctx_m = price_context(p, p - span, market, market_regular, calendar, prefix="mkt_")[MKT]
        out[WIN_PRICE] = np.column_stack([ctx.to_numpy(), ctx_m.to_numpy()])
        parts.append(out)
    window = pd.concat(parts).reindex(table.index)
    result = pd.concat([table, window], axis=1)
    result.to_parquet(config.ALL_NEWS_DIR / f"intraday_window{suffix}.parquet", index=False)
    np.save(config.ALL_NEWS_DIR / f"intraday_window{suffix}_emb.npy", np.load(config.ALL_NEWS_DIR / f"intraday{suffix}_emb.npy"))
    print(f"  intraday_window{suffix}: {result['X_excess'].notna().sum():,} rows with a full window", flush=True)


TIMING["intraday_window"] = ["minutes_since_open", "weekday", "beta"]
DESIGNS["intraday explain"] = ("intraday_window", "X", WIN_PRICE, news_columns("b_") + news_columns("d_"))
DESIGNS["intraday before"] = ("intraday_window", "Xpre", WIN_PRICE, news_columns("b_") + news_columns("d_"))
DESIGNS["intraday after"] = ("intraday_window", "Xpost", WIN_PRICE, news_columns("b_") + news_columns("d_"))


def run_window(mode: str = "dev") -> None:
    """The intraday window designs: whole window (P-30 -> P+30) with both models and every feature set;
    before (P-30 -> P) and after (P -> P+30) and the no-reaction-articles check with LightGBM.
    Part B (timing analysis), not a forecast. Writes outputs/timing/window_<mode>_metrics.csv and _comparisons.csv."""
    out = config.OUTPUT_DIR / "timing"
    out.mkdir(parents=True, exist_ok=True)
    plan = [("intraday explain", "excess", config.NV_MODELS, None, ""),
            ("intraday explain", "beta", ["lightgbm"], ["price", "price+news+emb"], ""),
            ("intraday before", "excess", ["lightgbm"], ["price", "price+news+emb"], ""),
            ("intraday after", "excess", ["lightgbm"], ["price", "price+news+emb"], ""),
            ("intraday explain", "excess", ["lightgbm"], ["price", "price+news+emb"], "_noreact")]
    metrics, comparisons = [], []
    for design, target, models, set_names, suffix in plan:
        preds = run_design(design, target, mode, models, set_names, suffix)
        m, c = score(preds, COMPARE)
        tag = {"design": design + (" (no reaction articles)" if suffix else ""), "target": target, "rows": "all"}
        metrics.append(m.assign(**tag))
        comparisons.append(c.assign(**tag))
        pd.concat(metrics).to_csv(out / f"window_{mode}_metrics.csv", index=False)
        pd.concat(comparisons).to_csv(out / f"window_{mode}_comparisons.csv", index=False)
