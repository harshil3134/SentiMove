"""The report: tables and charts from the saved forecasts, written to outputs/report/.

Nothing is trained here except one LightGBM used to show which features matter. Everything is
development years only (before HOLDOUT_START).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from sentimove.evaluation.metrics import direction_scores
from sentimove.features.build import CONTENT, CONTEXT, REACTION
from sentimove.data.calendar import build_calendar, to_ns
from sentimove.evaluation.splits import development_rows
from sentimove.events.targets import regular_bars

# Colours: a validated colour-blind-safe set, always in this order.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SET_ORDER = ["context", "context+content", "context+reaction", "all"]
SET_COLOUR = dict(zip(SET_ORDER, [BLUE, ORANGE, AQUA, YELLOW]))
SET_LABEL = {"context": "context", "context+content": "+ content", "context+reaction": "+ reaction", "all": "all three"}
MODEL_ORDER = ["ridge", "elastic_net", "lightgbm", "random_forest", "mlp", "gru"]
SESSIONS = ["regular", "pre", "after"]
SESSION_LABEL = {"regular": "during trading", "pre": "before the open", "after": "after the close"}
PATH_STEPS = 24                                   # 24 five-minute steps = 2 hours after the clock start
BAR_NS = 5 * 60 * 1_000_000_000
BEST = ("lightgbm", "all")


def style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")


def save(fig, out, name: str) -> str:
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    return name


# ------------------------------------------------------------------ price paths after the clock start
def price_paths(rows: pd.DataFrame) -> np.ndarray:
    """For each row: stock return minus market return (in %) at 5, 10, ... minutes after the clock
    start. NaN once the day's close is reached or a bar is missing."""
    market_raw = pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet")
    calendar = build_calendar(market_raw)
    market = regular_bars(market_raw, calendar)

    def paths_for(bars: pd.DataFrame, start: np.ndarray) -> np.ndarray:
        t, o, c = to_ns(bars["t"]), bars["o"].to_numpy(float), bars["c"].to_numpy(float)
        first = np.searchsorted(t, start, side="left")
        ok = (first < len(t)) & (t[np.clip(first, 0, len(t) - 1)] == start)
        idx = np.clip(first[:, None] + np.arange(PATH_STEPS)[None, :], 0, len(t) - 1)
        same = t[idx] == start[:, None] + np.arange(PATH_STEPS)[None, :] * BAR_NS      # same day, no gaps
        entry = o[np.clip(first, 0, len(t) - 1)][:, None]
        return np.where(ok[:, None] & same, (c[idx] / entry - 1) * 100, np.nan)

    out = np.full((len(rows), PATH_STEPS), np.nan)
    start = to_ns(rows["clock_start"])
    market_path = paths_for(market, start)
    for ticker, positions in rows.groupby("ticker").indices.items():
        bars = regular_bars(pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet"), calendar)
        out[positions] = paths_for(bars, start[positions]) - market_path[positions]
    return out


def path_chart(rows, paths, groups: dict[str, np.ndarray], title: str, out, name: str) -> str:
    """One panel per session; one line per group: the average path after the clock start."""
    minutes = np.arange(1, PATH_STEPS + 1) * 5
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=False)
    for ax, session in zip(axes, SESSIONS):
        in_session = (rows["session"] == session).to_numpy()
        ends = []
        for (label, mask), colour in zip(groups.items(), [ORANGE, BLUE, AQUA]):
            pick = in_session & mask
            mean = np.nanmean(paths[pick], axis=0)
            ax.plot(np.r_[0, minutes], np.r_[0, mean], color=colour, linewidth=2, label=f"{label} ({pick.sum():,})")
            ends.append((mean[-1], label, colour))
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        style(ax, f"News {SESSION_LABEL[session]}", "minutes after the clock start", "move vs market (%)" if session == "regular" else "")
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=1, labelcolor=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    return save(fig, out, name)


# ------------------------------------------------------------------ tables
def breakdown(pred: pd.DataFrame, by: pd.Series, label: str) -> pd.DataFrame:
    """Scores of the best model inside each group of `by` (a Series indexed like `pred` rows)."""
    model, features = BEST
    rows = []
    for task, metric in (("size", "mae"), ("direction", "auroc")):
        mine = pred[(pred["task"] == task) & (pred["model"] == model) & (pred["features"] == features)].set_index("row")
        base = pred[(pred["task"] == task) & (pred["model"] == ("stock_session_median" if task == "size" else "coin_flip"))].set_index("row")
        groups = by.reindex(mine.index)
        for key, idx in groups.groupby(groups).groups.items():
            part, ref = mine.loc[idx], base.loc[idx]
            if task == "size":
                err = np.abs(part["magnitude"] - part["predicted"]).mean()
                ref_err = np.abs(ref["magnitude"] - ref["predicted"]).mean()
                rows.append({label: key, "events": len(part), "size_error": err, "baseline_error": ref_err, "error_removed_%": 100 * (1 - err / ref_err)})
            else:
                rows.append({label: key, "direction_auroc": direction_scores(part["direction"].to_numpy(), part["predicted"].to_numpy())["auroc"]})
    table = pd.DataFrame(rows).groupby(label, sort=False).first()
    return table.round({"size_error": 4, "baseline_error": 4, "error_removed_%": 1, "direction_auroc": 3})


def fade_table(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    have = rows.dropna(subset=["peak", "fade"])
    share = (have["fade"] / have["peak"].abs()).where(have["peak"].abs() > 0.05)
    table = have.assign(given_back=share).groupby(by, observed=True).agg(
        events=("peak", "size"), median_peak=("peak", lambda s: s.abs().median()),
        median_fade=("fade", "median"), share_given_back=("given_back", "median"),
        median_close=("ret_close", lambda s: s.abs().median()))
    return table.round(3)


def markdown(table: pd.DataFrame) -> str:
    table = table.reset_index()

    def cell(column, value):
        if column == "year":
            return str(int(value))
        if column == "events" or isinstance(value, (int, np.integer)):
            return f"{int(value):,}"
        return str(value)

    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(c, v) for c, v in zip(table.columns, row)) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ the stage
def run() -> None:
    out = config.OUTPUT_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    models_dir = config.OUTPUT_DIR / "models"
    metrics = pd.read_csv(models_dir / "metrics.csv")
    comparisons = pd.read_csv(models_dir / "comparisons.csv")
    pred = pd.read_parquet(models_dir / "predictions.parquet")
    table = development_rows(pd.read_parquet(config.FEATURES_PATH), config.HOLDOUT_START).reset_index(drop=True)
    news = table[~table["is_control"]]
    mean = metrics.groupby(["task", "model", "features"]).mean(numeric_only=True)
    models = [m for m in MODEL_ORDER if m in set(metrics["model"])]
    baseline = mean.loc[("size", "stock_session_median", "none"), "mae"]
    figures = {}

    # 1. Size: error removed versus the baseline
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.19
    for k, name in enumerate(SET_ORDER):
        values = [100 * (1 - mean.loc[("size", m, name), "mae"] / baseline) for m in models]
        bars = ax.bar(np.arange(len(models)) + (k - 1.5) * (width + 0.01), values, width, color=SET_COLOUR[name], label=SET_LABEL[name])
        if name == "all":
            for bar, v in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.1f}", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(np.arange(len(models)), models)
    ax.legend(title="features used", fontsize=8.5, title_fontsize=8.5, frameon=False, ncols=4, loc="upper left", labelcolor=INK_2)
    ax.set_ylim(0, 7)
    style(ax, f"Size of the move: share of the baseline's error each model removes (baseline error {baseline:.4f})", "", "error removed (%)")
    ax.grid(axis="x", visible=False)
    figures["size"] = save(fig, out, "fig1_size_error_removed.png")

    # 2. Direction: AUROC against the coin flip
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for k, name in enumerate(SET_ORDER):
        values = [mean.loc[("direction", m, name), "auroc"] for m in models]
        ax.scatter(values, np.arange(len(models)) + (k - 1.5) * 0.15, s=60, color=SET_COLOUR[name], label=SET_LABEL[name], zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(0.5, color=INK, linewidth=1.2)
    ax.text(0.5003, len(models) - 0.45, "coin flip", fontsize=8.5, color=INK_2)
    ax.set_yticks(np.arange(len(models)), models)
    ax.set_xlim(0.49, 0.56)
    ax.invert_yaxis()
    ax.legend(title="features used", fontsize=8.5, title_fontsize=8.5, frameon=False, loc="lower right", labelcolor=INK_2)
    style(ax, "Direction: every model sits next to the coin flip (AUROC, 0.50 = no skill, 1.00 = perfect)", "AUROC")
    figures["direction"] = save(fig, out, "fig2_direction_auroc.png")

    # 3. What each feature group adds (size), with 95% ranges
    size_cmp = comparisons[(comparisons["task"] == "size") & (comparisons["comparison"] != "vs baseline")]
    names = ["content, given context", "reaction, given context", "content, given context and reaction"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True, sharex=True)
    for ax, name, colour in zip(axes, names, [ORANGE, AQUA, YELLOW]):
        part = size_cmp[size_cmp["comparison"] == name].set_index("model").reindex(models)
        scale = 100 / part["reference_error"]
        mid, low, high = part["gain"] * scale, part["low"] * scale, part["high"] * scale
        y = np.arange(len(models))
        ax.hlines(y, low, high, color=colour, linewidth=2)
        ax.scatter(mid, y, s=50, color=colour, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_yticks(y, models)
        style(ax, name.capitalize(), "error removed (%), with 95% range")
    axes[0].invert_yaxis()
    fig.suptitle("Size of the move: what each group of features adds. A range that crosses 0 is not a real gain.", x=0.01, ha="left", fontsize=12, color=INK)
    figures["gain"] = save(fig, out, "fig3_what_each_group_adds.png")

    # 4. News versus quiet times
    have = table.dropna(subset=["magnitude"])
    med = have.groupby(["session", "is_control"])["magnitude"].median().unstack().reindex(SESSIONS)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, (flag, label, colour) in enumerate([(False, "news event", BLUE), (True, "quiet time (control)", ORANGE)]):
        bars = ax.bar(np.arange(3) + (k - 0.5) * 0.36, med[flag], 0.34, color=colour, label=label)
        for bar, v in zip(bars, med[flag]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5, color=INK_2)
    ax.set_xticks(np.arange(3), [SESSION_LABEL[s] for s in SESSIONS])
    ax.legend(fontsize=8.5, frameon=False, labelcolor=INK_2)
    style(ax, "Typical 60-minute move after the clock start (median, % vs market)", "", "move (%)")
    ax.grid(axis="x", visible=False)
    figures["control"] = save(fig, out, "fig4_news_vs_quiet.png")

    # 5 & 6. Average price path after the clock start
    news = news.reset_index(drop=True)
    paths = price_paths(news)
    tone = news["fb_tone"].to_numpy()
    figures["tone"] = path_chart(news, paths, {"negative news": tone < -0.3, "neutral": np.abs(tone) <= 0.3, "positive news": tone > 0.3},
                                 "After the clock starts, does the stock follow the tone of the news? (average path, FinBERT tone)", out, "fig5_path_by_tone.png")
    react = (news["react_ret"] - news["react_mkt"]).to_numpy()
    big = np.nanquantile(np.abs(react), 0.8)
    figures["react"] = path_chart(news, paths, {"first reaction down": react < -big, "small reaction": np.abs(react) <= big, "first reaction up": react > big},
                                  f"Spike and fade: after a strong first reaction (top 20%, beyond ±{big:.2f}%), does the move continue or reverse?", out, "fig6_path_by_first_reaction.png")

    # 7. Which features the best model leans on
    from sentimove.models import load
    from sentimove.studies.train import load_rows
    train = load_rows("intraday", config.TRAIN_TICKERS)
    train = train[train["clock_start"] < pd.Timestamp(f"{max(config.TEST_YEARS)}-01-01", tz="UTC")]
    columns = CONTEXT + CONTENT + REACTION
    lgbm = load("lightgbm").make("size", {"n_estimators": 400, "num_leaves": 15}, config.SEED).fit(train[columns], train["magnitude"])
    gain = pd.Series(lgbm.regressor_.booster_.feature_importance(importance_type="gain"), index=columns)
    gain = 100 * gain / gain.sum()
    group = {**{c: "context" for c in CONTEXT}, **{c: "content" for c in CONTENT}, **{c: "reaction" for c in REACTION}}
    colour = {"context": BLUE, "content": ORANGE, "reaction": AQUA}
    top = gain.sort_values(ascending=False).head(18)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.barh(top.index, top.to_numpy(), color=[colour[group[c]] for c in top.index], height=0.7)
    for name, c in colour.items():
        ax.barh([top.index[0]], [0], color=c, label=f"{name} ({gain[[k for k, g in group.items() if g == name]].sum():.0f}% in total)")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right", labelcolor=INK_2)
    style(ax, "What LightGBM uses to predict the size of the move (share of total gain, %)", "share of the model's total improvement (%)")
    ax.grid(axis="y", visible=False)
    figures["importance"] = save(fig, out, "fig7_feature_importance.png")

    # ---------------------------------------------------------------- tables
    def pivot(task, metric):
        t = mean.loc[task][metric].unstack()
        rows_ = [m for m in models if m in t.index]
        return t.loc[rows_, SET_ORDER].rename(columns=SET_LABEL).round(4)

    info = pred.drop_duplicates("row").set_index("row")
    by_session = breakdown(pred, info["session"].map(SESSION_LABEL), "session")
    by_year = breakdown(pred, info["year"], "year")
    scored = table[~table["is_control"] & table["excess_60"].notna()].reset_index(drop=True)      # same order as train.load_rows
    type_rows = []
    for flag in [c for c in CONTENT if c.startswith("is_") and c != "is_newsdesk"]:
        part = breakdown(pred, (scored[flag] > 0).map({True: flag[3:], False: None}).dropna(), "headline type")
        type_rows.append(part)
    by_type = pd.concat(type_rows).sort_values("error_removed_%", ascending=False)
    fade_session = fade_table(table.assign(kind=np.where(table["is_control"], "quiet time", "news"),
                                           session=table["session"].map(SESSION_LABEL)), ["session", "kind"])
    typed = news.assign(**{"headline type": news[[c for c in CONTENT if c.startswith("is_") and c != "is_newsdesk"]].idxmax(axis=1).str[3:]})
    typed.loc[news[[c for c in CONTENT if c.startswith("is_") and c != "is_newsdesk"]].max(axis=1) == 0, "headline type"] = "other"
    fade_type = fade_table(typed, ["headline type"]).sort_values("median_peak", ascending=False)
    cmp = comparisons.assign(result=comparisons["gain_pct"].round(2).astype(str) + np.where(comparisons["real"], " (real)", ""))
    cmp_tables = {task: cmp[cmp["task"] == task].pivot(index="model", columns="comparison", values="result").reindex(models) for task in ("direction", "size")}

    for name, frame in [("size_error", pivot("size", "mae")), ("direction_auroc", pivot("direction", "auroc")), ("by_session", by_session),
                        ("by_year", by_year), ("by_headline_type", by_type), ("fade_by_session", fade_session), ("fade_by_headline_type", fade_type),
                        ("feature_importance", gain.sort_values(ascending=False).round(2).rename("share_of_gain_%").to_frame())]:
        frame.to_csv(out / f"{name}.csv")

    from sentimove.report.overnight import section
    overnight = section(out)
    from sentimove.report.news_value import section as news_value_section
    news_value = news_value_section(out)
    from sentimove.report.all_news import section as all_news_section
    all_news = all_news_section(out)
    from sentimove.report.timing import summary_section, write as write_timing
    timing = summary_section()
    write_timing(out)

    best_err = mean.loc[("size", *BEST), "mae"]
    best_auc = mean.loc["direction"]["auroc"].drop(index=["coin_flip", "last_30min_sign"], level=0, errors="ignore").max()
    n_events = pred.drop_duplicates("row").shape[0]
    text = f"""# SentiMove: does financial news move stock prices?

**Question.** When news about a company comes out, does what it says help predict how the stock moves
next, beyond what prices alone tell us? And when exactly does the price react?

**Data.** Benzinga news with exact publication times and 5-minute prices from Alpaca, for the 100 most
heavily traded US stocks plus SPY (the market), January 2016 to November 2026; for the timing analysis
also 1-minute prices and SEC filing times. Every move is measured against the market (stock minus SPY).

**Method.** Every forecast uses only what was known at the moment it is made (prices from bars already
closed, articles already published). Models are trained only on earlier years: walk-forward test years
{config.TEST_YEARS[0]}–{config.TEST_YEARS[-1]}, then a 2024–2025 holdout and a 2026 test on data downloaded after the
design was frozen. A gain counts as real only if it survives a day-block bootstrap with Holm correction.

**This report has two parts.**
- **Part A, prediction studies (this file):** study 1, the 60 minutes after news (sections 1–8);
  study 2, overnight news (section 9); study 3, a strong price model plus FinBERT embeddings (section 10);
  study 4, every relevant article (section 11).
- **Part B, timing analysis ([`timing.md`](timing.md)):** when prices react around an article, minute by
  minute. It looks at prices on both sides of each article, so it explains rather than predicts.

## Key findings

1. **Overnight, news has a large and measurable effect.** When the model reads every relevant article
   published since the close, news accounts for much of the close-to-open move: direction AUROC rises
   from 0.53 (prices alone) to 0.63 in 2020–2023 and to 0.60 in 2024–2025, large-move prediction improves
   by 7.1–8.4% and size by 5.6–7.8% (study 4, LightGBM). This holds without articles that report the move itself.
2. **Most of it is priced in before the open.** By 9:00 am pre-market trading has absorbed about half of
   the overnight move, so a forecast made at 9:00 gains little from the news, and a nightly long/short
   portfolio earns about nothing after costs in 2024–2026.
3. **During trading hours, news does not predict direction** (AUROC about 0.50 in every study); it helps a
   little with the size of the move. The reason is timing (Part B): 80–84% of the move around an article
   happens before Benzinga publishes it.
4. **Reading the right articles matters.** Earlier designs read only the first headline after the close
   (often not about the company) and understated the news effect (study 3: direction AUROC 0.55 → 0.58).
5. **Daily price features** (momentum, RSI, moving averages, earnings timing) help more than news content
   for predicting the size of moves (4–12%).

## Part A, study 1: the 60 minutes after news

Scores in sections 1–8 are for {n_events:,} news events in the test years {config.TEST_YEARS[0]}–{config.TEST_YEARS[-1]}.
- **Direction:** the best AUROC of any model is {best_auc:.3f} (0.500 is a coin flip). No model beats the coin flip in the significance test.
- **Size of the move:** the best model (LightGBM, all features) has an average error of {best_err:.4f} percentage points against {baseline:.4f} for the baseline, {100 * (1 - best_err / baseline):.1f}% lower.
- Feature groups: *context* = timing, earlier news and price before the article; *content* = what the article says (sentiment, FinBERT, headline type); *reaction* = price move between the article and the clock start.

## 1. Size of the move

![]({figures['size']})

Average error in percentage points (lower is better; baseline {baseline:.4f}):

{markdown(pivot('size', 'mae'))}

## 2. Direction

![]({figures['direction']})

AUROC (0.50 = coin flip):

{markdown(pivot('direction', 'auroc'))}

## 3. What each feature group adds

![]({figures['gain']})

Share of error removed, in %. "(real)" = still significant after correcting for {len(comparisons) // 2} comparisons per target
(day-block bootstrap, {config.BOOTSTRAP_SAMPLES:,} resamples, Holm correction).

Size:

{markdown(cmp_tables['size'])}

Direction:

{markdown(cmp_tables['direction'])}

## 4. Do stocks move more after news than at quiet times?

![]({figures['control']})

## 5. After the clock starts, does the stock follow the tone of the news?

![]({figures['tone']})

Lines are averages over many events; the number of events is in each legend. Note the scale: the gaps between the
lines are a few hundredths of one percent, far smaller than a typical single move (0.2–0.6%), which is why no model
can call the direction of an individual event.

## 6. Spike and fade

![]({figures['react']})

Peak = the largest move reached between the clock start and the close. Fade = how much of that peak was given back
by the close. Share given back = fade ÷ peak (median).

{markdown(fade_session)}

By headline type (news events only; each event is filed under its strongest type):

{markdown(fade_type)}

## 7. Where the best model works (LightGBM, all features)

By session:

{markdown(by_session)}

By year:

{markdown(by_year)}

By headline type (an event can have several types):

{markdown(by_type)}

## 8. What the model uses

![]({figures['importance']})

{overnight}

{news_value}

{all_news}

{timing}
## Conclusion

Financial news clearly moves stock prices. When the market is closed, the effect is large and can be
measured: reading every relevant article published overnight explains a substantial part of the move to
the next open, in direction, size and the chance of a large move, in every test period. But the effect is
quickly priced in. By 9:00 am pre-market trading has absorbed most of it, and during trading hours prices
react before the news article is even published, because the information reaches the market first through
other channels. So news is valuable for understanding and for measuring risk (how big a move will be,
whether a large move is coming), but with a public news feed like Benzinga it does not give a forecast of
direction that can be traded after costs.

## Limits

- **Stocks:** 100 heavily traded US stocks; thinly traded stocks may behave differently.
- **One news source:** Benzinga via Alpaca. Its delay behind the real event is irregular (Part B); faster
  sources (press-release wires, Dow Jones, Bloomberg) have no free history.
- **Reused test periods:** the 2024–2025 holdout was used by studies 2, 3 (twice) and 4, and 2026 by
  studies 3 and 4, so for study 4 they are reruns of periods already seen, not fresh tests.
- **2026 news feed:** Benzinga's 2026 feed looks different (39% of articles stamped at exactly :01 or :31
  past the hour against 6% in 2025, twice as many stock-mornings with news), which weakens 2026 results.
- **Relevance filter:** keyword-based (company names, round-up and filler patterns); checked by hand on
  random samples but not perfect.
- **Earnings dates** are taken from earnings headlines in the news itself.
- **Trading results** assume 0.10% cost per leg; real after-hours and pre-market spreads are wider.
- **Study 1:** the prediction starts at the clock start (the next 5-minute bar, or the next open); news in
  the last hour of trading has no 60-minute target; summaries exist only from 2020; the neural models use
  one fixed size each.
- **Side experiments that did not help** (LLM headline scores, the He 2023 word-count method, a larger
  embedding model, fine-tuned FinBERT) are described in the README; their code is in git history.
"""
    (out / "report.md").write_text(text)
    print(f"report written to {out / 'report.md'} with {len(figures)} figures")
