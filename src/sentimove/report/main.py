"""Part A of the report, outputs/report/report.md: the three main studies, every one reading every relevant
article known at the moment of prediction (studies/main.py). Reads outputs/studies_<mode>/, the target
versions and no-reaction check in outputs/all_news_<mode>/, and the tuning check in outputs/tuning/.

The first-article design these studies replaced is in earlier_design.md (report/build.py); the timing
analysis in timing.md (report/timing.py).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from sentimove.data.final_2026 import use_final_paths
from sentimove.evaluation.metrics import direction_scores
from sentimove.report.build import BLUE, INK, INK_2, MUTED, ORANGE, markdown, save, style
from sentimove.report.timing import summary_section
from sentimove.studies.all_news import load_design
from sentimove.studies.main import MODELS, STUDIES, out_dir

PERIODS = {"dev": "2020–2023", "holdout": "2024–2025", "final_2026": "2026"}
LABEL = {"ridge": "ridge", "elastic_net": "elastic net", "lightgbm": "LightGBM", "random_forest": "random forest", "mlp": "MLP"}
TASK = {"direction": "direction", "large": "large move", "size": "size"}
FULL = "price+news+emb"
OUT = config.OUTPUT_DIR / "report"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    m, c = [], []
    for mode, period in PERIODS.items():
        if (out_dir(mode) / "metrics.csv").exists():
            m.append(pd.read_csv(out_dir(mode) / "metrics.csv").assign(period=period))
            c.append(pd.read_csv(out_dir(mode) / "comparisons.csv").assign(period=period))
    return pd.concat(m, ignore_index=True), pd.concat(c, ignore_index=True)


def pick(m, design, task, rows="all"):
    return m[(m["design"] == design) & (m["task"] == task) & (m["rows"] == rows)]


def value(m, design, task, model, features, period, col, rows="all") -> float:
    s = pick(m, design, task, rows)
    s = s[(s["model"] == model) & (s["features"] == features) & (s["period"] == period)][col]
    return float(s.iloc[0]) if len(s) else np.nan


def gain(c, design, task, model, period, comparison="news+embeddings", rows="all") -> str:
    s = c[(c["design"] == design) & (c["task"] == task) & (c["model"] == model) & (c["period"] == period)
          & (c["comparison"] == comparison) & (c["rows"] == rows)]
    if s.empty:
        return ""
    r = s.iloc[0]
    return f"{r['gain_pct']:+.1f}%" + (" ✓" if r["real"] else "")


# ------------------------------------------------------------------ tables
def auroc_table(m, design, task="direction", rows="all") -> pd.DataFrame:
    """Per model and period: AUROC price → price + news scores → + embeddings."""
    col = "mae" if task == "size" else "auroc"
    fmt = "{:.3f}"
    out = []
    for model in MODELS:
        row = {"model": LABEL[model]}
        for period in PERIODS.values():
            v = [value(m, design, task, model, f, period, col, rows) for f in ("price", "price+news", FULL)]
            row[period] = " → ".join(fmt.format(x) for x in v) if not np.isnan(v[0]) else ""
        out.append(row)
    return pd.DataFrame(out).set_index("model")


def gain_table(c, design, rows="all") -> pd.DataFrame:
    """Error removed by adding the news (scores + embeddings) to the price model, per task, model and period."""
    out = []
    for task in TASK:
        for model in MODELS:
            out.append({"task": TASK[task], "model": LABEL[model],
                        **{p: gain(c, design, task, model, p, rows=rows) for p in PERIODS.values()}})
    return pd.DataFrame(out).set_index(["task", "model"])


def embedding_table(c, design) -> pd.DataFrame:
    """What the embeddings add on top of the news scores (both with prices)."""
    out = []
    for model in MODELS:
        out.append({"model": LABEL[model], **{f"{TASK[t]}, {p}": gain(c, design, t, model, p, "embeddings over news")
                                              for t in ("direction", "large") for p in PERIODS.values()}})
    return pd.DataFrame(out).set_index("model")


def by_year(design) -> pd.DataFrame:
    """LightGBM direction AUROC per test year, price vs price + all news (2020-2023 walk-forward and the two tests)."""
    rows = []
    for mode in PERIODS:
        f = out_dir(mode) / "predictions.parquet"
        if not f.exists():
            continue
        p = pd.read_parquet(f, columns=["design", "task", "model", "features", "year", "label", "predicted"])
        p = p[(p["design"] == design) & (p["task"] == "direction") & (p["model"] == "lightgbm")]
        for year, g in p.groupby("year"):
            a = {f: direction_scores(x["label"].to_numpy(), x["predicted"].to_numpy())["auroc"] for f, x in g.groupby("features")}
            rows.append({"test": str(year) if mode == "dev" else PERIODS[mode], "events": len(g) // 3,
                         "price": f"{a['price']:.3f}", "price + all news": f"{a[FULL]:.3f}"})
    return pd.DataFrame(rows).set_index("test")


def by_earnings(design) -> pd.DataFrame:
    """LightGBM, 2020-2023: direction AUROC and size error with and without an earnings article in the news."""
    use_final_paths()
    table, _, _ = load_design(design, "excess", "2024-01-01")
    col = "d_is_earnings" if design == "intraday" else "n_is_earnings"
    earn = table[col].fillna(0).to_numpy() > 0
    p = pd.read_parquet(out_dir("dev") / "predictions.parquet")
    p = p[(p["design"] == design) & (p["model"] == "lightgbm")]
    rows = []
    for name, flag in (("with an earnings article", True), ("without", False)):
        sel = p[earn[p["row"].to_numpy()] == flag]
        d = sel[sel["task"] == "direction"]
        a = {f: direction_scores(x["label"].to_numpy(), x["predicted"].to_numpy())["auroc"] for f, x in d.groupby("features")}
        s = sel[sel["task"] == "size"]
        mae = {f: float(np.abs(x["magnitude"] - x["predicted"]).mean()) for f, x in s.groupby("features")}
        rows.append({"news": name, "events": len(d) // 3, "median move (%)": round(float(d["magnitude"].median()), 2),
                     "direction AUROC, price → all news": f"{a['price']:.3f} → {a[FULL]:.3f}",
                     "size error, price → all news": f"{mae['price']:.3f} → {mae[FULL]:.3f}"})
    return pd.DataFrame(rows).set_index("news")


def target_versions() -> pd.DataFrame:
    """Study 3 with LightGBM: the three target versions and the check without reaction headlines."""
    rows = []
    names = [("explain", "excess", "minus SPY"), ("explain", "beta", "minus beta × SPY"), ("explain", "raw", "raw move"),
             ("explain (no reaction articles)", "excess", "minus SPY, no reaction headlines")]
    for design, target, label in names:
        row = {"target": label}
        for mode, period in PERIODS.items():
            f = config.OUTPUT_DIR / f"all_news_{mode}" / "metrics.csv"
            m = pd.read_csv(f)
            m = m[(m["design"] == design) & (m["target"] == target) & (m["model"] == "lightgbm")
                  & (m["task"] == "direction") & (m["rows"] == "all")].set_index("features")["auroc"]
            row[period] = f"{m['price']:.3f} → {m[FULL]:.3f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("target")


def data_table() -> pd.DataFrame:
    use_final_paths()
    rows = []
    for design in STUDIES:
        for mode, period in PERIODS.items():
            before = {"dev": "2024-01-01", "holdout": "2026-01-01", "final_2026": "2100-01-01"}[mode]
            t, _, _ = load_design(design, "excess", before)
            first = {"dev": "2020-01-01", "holdout": "2024-01-01", "final_2026": "2026-01-01"}[mode]
            t = t[t["clock_start"] >= pd.Timestamp(first, tz="UTC")]
            n = t["b_articles"] if design == "intraday" else t["n_articles"]
            rows.append({"study": STUDIES[design], "test period": period, "rows": len(t),
                         "articles per row (mean)": round(float(n.mean()), 2),
                         "rows with 2+ articles": f"{(n > 1).mean():.0%}",
                         "median move (%)": round(float(t["magnitude"].median()), 2)})
    return pd.DataFrame(rows).set_index(["study", "test period"])


# ------------------------------------------------------------------ figures
def _save(fig, name: str) -> str:
    """Like build.save, but keeps the layout already set (room for a legend below the plots)."""
    fig.patch.set_facecolor("#fcfcfb")
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    return name


def articles_chart() -> str:
    """Overnight, 2016-2023: how many relevant articles a stock-morning has, and how big its close-to-open move is."""
    use_final_paths()
    t = pd.read_parquet(config.ALL_NEWS_DIR / "overnight.parquet", columns=["clock_start", "n_articles", "B_excess"])
    t = t[(t["clock_start"] < pd.Timestamp("2024-01-01", tz="UTC")) & t["B_excess"].notna()]
    bucket = t["n_articles"].clip(upper=6).astype(int)
    labels = ["1", "2", "3", "4", "5", "6+"]
    share = bucket.value_counts(normalize=True).sort_index()
    move = t["B_excess"].abs().groupby(bucket).median()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].bar(labels, 100 * share.to_numpy(), color=BLUE, width=0.6)
    for x, y in zip(labels, 100 * share.to_numpy()):
        axes[0].text(x, y + 1, f"{y:.0f}%", ha="center", fontsize=8, color=INK_2)
    style(axes[0], "Relevant articles per stock-morning", "articles since the previous close, by 9:00 am", "share of stock-mornings (%)")
    axes[1].bar(labels, move.to_numpy(), color=ORANGE, width=0.6)
    for x, y in zip(labels, move.to_numpy()):
        axes[1].text(x, y + 0.03, f"{y:.2f}", ha="center", fontsize=8, color=INK_2)
    style(axes[1], "Median close → open move (minus SPY)", "articles since the previous close, by 9:00 am", "move (%)")
    fig.suptitle(f"{1 - share.iloc[0]:.0%} of stock-mornings have more than one relevant article, and those move more (2016–2023)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    return save(fig, OUT, "fig_articles_per_morning.png")



def chart(m, design, number) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, sharex=True)
    for ax, period in zip(axes, PERIODS.values()):
        y = np.arange(len(MODELS))[::-1]
        a = [value(m, design, "direction", x, "price", period, "auroc") for x in MODELS]
        b = [value(m, design, "direction", x, FULL, period, "auroc") for x in MODELS]
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#c3c2b7", linewidth=2)
        ax.scatter(a, y, s=55, color=BLUE, label="prices only", zorder=3)
        ax.scatter(b, y, s=55, color=ORANGE, label="prices + all news", zorder=3)
        ax.axvline(0.5, color="#c3c2b7", linestyle="--", linewidth=1)
        ax.set_xlim(0.48, 0.65)                          # same scale in all three studies
        ax.set_yticks(y, [LABEL[x] for x in MODELS])
        style(ax, period, "direction AUROC (0.50 = coin flip)")
    fig.suptitle(f"{STUDIES[design]}: direction AUROC, prices only vs prices + every relevant article",
                 x=0.01, ha="left", fontsize=12, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=INK_2, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, f"fig_study{number}_direction.png")


def overview_chart(m) -> str:
    """LightGBM direction and large-move AUROC, price vs all news, for the three studies and periods."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, task, title in zip(axes, ("direction", "large"), ("direction (up or down vs the market)", "large move (top 10%)")):
        x = np.arange(len(PERIODS))
        for k, (design, colour) in enumerate(zip(STUDIES, ("#898781", BLUE, ORANGE))):
            a = [value(m, design, task, "lightgbm", "price", p, "auroc") for p in PERIODS.values()]
            b = [value(m, design, task, "lightgbm", FULL, p, "auroc") for p in PERIODS.values()]
            ax.plot(x, b, color=colour, marker="o", linewidth=2, label=f"{STUDIES[design]}, + all news")
            ax.plot(x, a, color=colour, marker="o", linewidth=1.2, linestyle=":", alpha=0.8, label=f"{STUDIES[design]}, prices only")
        ax.set_xticks(x, list(PERIODS.values()))
        style(ax, title, "test period", "AUROC")
    fig.suptitle("LightGBM: what reading every relevant article adds, by study", x=0.01, ha="left", fontsize=12, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK_2, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return _save(fig, "fig_studies_overview.png")


# ------------------------------------------------------------------ the report
def write() -> str:
    m, c = load()
    v = lambda design, task, f, period, col="auroc", model="lightgbm", rows="all": value(m, design, task, model, f, period, col, rows)
    g = lambda design, task, period, model="lightgbm", rows="all": gain(c, design, task, model, period, rows=rows).replace(" ✓", "")
    pair = lambda design, task, period: f"{v(design, task, 'price', period):.2f} → {v(design, task, FULL, period):.2f}"
    figs = {d: chart(m, d, i + 1) for i, d in enumerate(STUDIES)}
    overview = overview_chart(m)
    articles_fig = articles_chart()
    data = data_table()
    data.to_csv(OUT / "studies_data.csv")
    D, H, F = PERIODS["dev"], PERIODS["holdout"], PERIODS["final_2026"]
    sections = []
    for i, design in enumerate(STUDIES):
        sections.append((design, i + 1, auroc_table(m, design), auroc_table(m, design, "large"),
                         auroc_table(m, design, "size"), gain_table(c, design), embedding_table(c, design), by_year(design)))
        for name, frame in (("direction", sections[-1][2]), ("gains", sections[-1][5])):
            frame.to_csv(OUT / f"study{i + 1}_{name}.csv")

    def block(design, n, auc, large, size, gains, emb, years, intro, after=""):
        return f"""## {STUDIES[design]}

{intro}

![]({figs[design]})

**Direction AUROC** (0.50 = coin flip), prices only → + news scores → + headline embeddings:

{markdown(auc)}

**Large-move AUROC** (top 10% of training-period moves), same order:

{markdown(large)}

**Size of the move**, mean absolute error in percentage points (lower is better), same order:

{markdown(size)}

**Error removed by adding the news** (scores + embeddings) to the price model, in % of the price model's
error (log loss for direction and large moves, absolute error for size; ✓ = real after the day-block
bootstrap and Holm correction):

{markdown(gains)}

**What the embeddings add over the news scores alone:**

{markdown(emb)}

**LightGBM by test year:**

{markdown(years)}
{after}"""

    s1, s2, s3 = sections
    clean = auroc_table(m, "intraday", rows="clean")
    earn3 = by_earnings("explain")
    earn1 = by_earnings("intraday")
    text = f"""# SentiMove: does financial news move stock prices?

**Question.** When news about a company comes out, does what it says help predict how the stock moves
next, beyond what prices alone tell us? And when exactly does the price react?

**Data.** Benzinga news with exact publication times and 5-minute prices from Alpaca, for the 100 most
heavily traded US stocks plus SPY (the market), January 2016 to November 2026; for the timing analysis
also 1-minute prices and SEC filing times. Every move is measured against the market (stock minus SPY).

**Design.** Every study reads **every relevant article known at the moment of prediction**: articles about
the company (relevance filter), each scored for sentiment and turned into a FinBERT embedding, then
combined (counts, weighted average tones, extremes, headline types, the average embedding). Nothing
published after the prediction time is used.

**Method.** Five models (ridge, elastic net, LightGBM, random forest, MLP), each trained with prices only
and with prices plus the news. Models are trained only on earlier years: walk-forward test years
{D}, then the {H} holdout and the {F} test. A gain counts as real only if it survives a day-block
bootstrap with Holm correction.

**This report has two parts.**
- **Part A, prediction studies (this file):** study 1, intraday (the 60 minutes after a news burst);
  study 2, overnight forecast (9:00 → open); study 3, overnight explain (close → open).
- **Part B, timing analysis ([`timing.md`](timing.md)):** when prices react around an article, minute by
  minute. It looks at prices on both sides of each article, so it explains rather than predicts.
- Also: [`earlier_design.md`](earlier_design.md), the first version of the studies, which read only one
  headline per event, and [`../tuning/tuning.md`](../tuning/tuning.md), the hyperparameter tuning check.

![]({overview})

## Key findings

1. **Overnight, news explains a large part of the move (study 3).** Reading every relevant article
   published since the close, LightGBM's direction AUROC for the close-to-open move rises from
   {pair('explain', 'direction', D)} in {D} and {pair('explain', 'direction', H)} in {H}; large-move
   forecasts improve by {g('explain', 'large', D)} and {g('explain', 'large', H)}, size by
   {g('explain', 'size', D)} and {g('explain', 'size', H)}. Every model agrees.
2. **Most of it is priced in by 9:00 am (study 2).** A forecast made at 9:00 from the same news gains much
   less: direction AUROC {pair('forecast', 'direction', D)} ({D}) and {pair('forecast', 'direction', H)} ({H}).
3. **During trading hours, news does not predict direction (study 1):** AUROC {pair('intraday', 'direction', D)}
   ({D}). It helps a little with the size of the move. The reason is timing (Part B): 80–84% of the move
   around an article happens before Benzinga publishes it.
4. **Reading every article matters.** The earlier design read one headline per event and found a direction
   AUROC of 0.58 overnight; reading every relevant article gives {v('explain', 'direction', FULL, D):.2f}
   ([`earlier_design.md`](earlier_design.md)).
5. **2026 is weaker in every study**, after a change in Benzinga's feed (39% of 2026 articles are stamped
   at exactly :01 or :31 past the hour, against 6% in 2025).
6. **Tuning does not change the picture:** an Optuna search for every model moves direction AUROC by at
   most about 0.005 ([`tuning.md`](../tuning/tuning.md)).

## Data and preprocessing

- **Articles.** 501,266 (stock, article) pairs from 349,251 Benzinga articles. A pair is *relevant* if the
  headline or summary names the company or only this stock is tagged, and it is not a round-up (more than
  5 stocks tagged, or "stocks moving in pre-market"-style headlines) or filler: 246,448 relevant pairs.
  Articles tagging one stock weigh 1, those tagging 2–5 stocks 0.5. About 3.5% report a move already
  made ("shares slide"); study 3 is also run without them.
- **Scores per article.** VADER compound score; Loughran–McDonald tone (positive − negative words) /
  (positive + negative + 1) and uncertainty words; FinBERT tone (P(positive) − P(negative)) and P(neutral);
  headline types (earnings, guidance, analyst, merger, legal, product, options, reactive, says up / down);
  whether it has a summary, tags a single stock, comes from the news desk. FinBERT embedding: the mean of
  the last hidden layer over the headline's tokens (768 numbers, at most 64 tokens).
- **One row per prediction.** Overnight (studies 2–3): one row per stock and trading morning with relevant
  news after the previous close and by 9:00 am. Intraday (study 1): one row per 5-minute clock start during
  trading hours with relevant news, with two blocks: this burst and the whole day so far. Per block: number
  of articles, weighted number, single-stock and reactive counts, articles in the last hour, hours since
  the first article, weighted average of each score, lowest and highest FinBERT and VADER tone, and whether
  any article has each headline type; plus the weighted average embedding, squeezed to 32 numbers by a PCA
  fitted on training years only.
- **Prices.** Stock and SPY return over the 5, 30 and 60 minutes before the prediction, the move since the
  open and since the previous close, 20-day volatility of daily returns, volume in the last 30 minutes
  against the usual pace; overnight also daily momentum (5, 20, 60 days), RSI, distance from the 20- and
  50-day averages and the 52-week high, the usual gap, earnings timing, and the stock's usual reaction to
  news. Calendar: weekday, days the market was closed, half days, minutes since the open, the stock's beta.
- **Targets.** Study 1: the stock's move over the 60 minutes after the clock start minus SPY's. Study 2:
  the move from the last price known at 9:00 to the open, minus SPY's from the time of that price. Study 3:
  previous close to the open, minus SPY's. Direction = above zero; size = absolute value; large move = above
  the 90th percentile of training-period sizes. Checks: minus beta × SPY (beta from the previous 250 days)
  and the raw move.
- **Gaps and scale.** Linear models and the MLP fill gaps with the training median, standardise every
  input and cap it at ±5 standard deviations; size models learn log(1 + size). LightGBM handles gaps itself.

{markdown(data)}

![]({articles_fig})

The earlier design read only the first of these articles; here every one is read.

{block(*s1, intro=f'''Each burst of relevant news during trading hours (articles with the same 5-minute clock start),
with every relevant article on the stock earlier that day, predicts the move over the next 60 minutes.
On "clean" rows (no further news on the stock within the hour) direction AUROC, same order:

{markdown(clean)}''', after=f'''
**With and without an earnings article earlier that day** (LightGBM, {D}):

{markdown(earn1)}

News does not predict the direction of the next hour, in any model or period. Its gains on large-move and
size forecasts are small (gains table above).
''')}
{block(*s2, intro='''All relevant news since the previous close, read at 9:00 am with prices up to 9:00, predicts the move from 9:00
to the open. This is the honest overnight forecast: everything it uses is known at 9:00.''', after='''
Pre-market trading between the close and 9:00 has already absorbed much of the news, so the gain over
prices alone is small.
''')}
{block(*s3, intro='''All relevant news since the previous close, with prices up to the close, against the move from the close to
the open. This is **not a forecast**: news keeps arriving during the move. It measures how much of the
overnight move the news accounts for (as in Boudoukh et al. 2019).''', after=f'''
**Target versions and the check without reaction headlines** (LightGBM, direction AUROC, price → all news):

{markdown(target_versions())}

**With and without an earnings article** (LightGBM, {D}):

{markdown(earn3)}
''')}
{summary_section()}
## Conclusion

Financial news clearly moves stock prices. When the market is closed, reading every relevant article
published overnight explains a substantial part of the move to the next open, in direction, size and the
chance of a large move, with every model and in every test period. But the effect is quickly priced in. By
9:00 am pre-market trading has absorbed most of it, and during trading hours prices react before the news
article is even published, because the information reaches the market first through other channels. So
news is valuable for understanding and for measuring risk (how big a move will be, whether a large move is
coming), but with a public news feed like Benzinga it does not give a forecast of direction that can be
traded after costs.

## Limits

- **Stocks:** 100 heavily traded US stocks; thinly traded stocks may behave differently.
- **One news source:** Benzinga via Alpaca. Its delay behind the real event is irregular (Part B); faster
  sources (press-release wires, Dow Jones, Bloomberg) have no free history.
- **Reused test periods:** the {H} holdout and the {F} test were already used by the earlier design, so
  here they are reruns of periods already seen, not fresh tests.
- **2026 news feed:** Benzinga's 2026 feed looks different (39% of articles stamped at exactly :01 or :31
  past the hour against 6% in 2025, twice as many stock-mornings with news), which weakens 2026 results.
- **Relevance filter:** keyword-based (company names, round-up and filler patterns); checked by hand on
  random samples but not perfect.
- **Earnings dates** are taken from earnings headlines in the news itself.
- **No GRU:** the earlier design's GRU read the price bars before each prediction, which these tables do
  not hold.
- **Side experiments that did not help** (LLM headline scores, the He 2023 word-count method, a larger
  embedding model, fine-tuned FinBERT) are described in the README; their code is in git history.
"""
    (OUT / "report.md").write_text(text)
    return str(OUT / "report.md")
