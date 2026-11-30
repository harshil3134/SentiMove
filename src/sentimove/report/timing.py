"""Part B of the report: the timing analysis, written to its own file, outputs/report/timing.md.

Part A (report.md) holds the prediction studies: forecasts made only from what was known at the time.
Part B explains WHEN prices react to news during trading hours, looking on both sides of the article,
so none of it is a forecast. It reads only outputs/timing/ (studies/timing.py, studies/all_news.timing_check
and run_window) and draws figures 15 and 16.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from sentimove.report.build import BLUE, INK, INK_2, MUTED, ORANGE, SURFACE, markdown, save, style

GREY = "#898781"


def reaction_chart(out=None) -> str:
    out = out or config.OUTPUT_DIR / "report"
    p = pd.read_csv(config.OUTPUT_DIR / "timing" / "minute_paths.csv")
    start = p.iloc[0]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.axvspan(-30, 0, color="#f1f0eb", zorder=0)
    ax.text(-29, 0.068, "before the article", fontsize=9, color=MUTED)
    ax.text(1, 0.068, "after the article", fontsize=9, color=MUTED)
    lines = [("positive", BLUE, "strongly positive headlines"), ("negative", ORANGE, "strongly negative headlines"),
             ("neutral", GREY, "neutral headlines")]
    for name, colour, label in lines:
        y = p[f"{name}_mean"] - start[f"{name}_mean"]               # 0 = the price 30 minutes before the article
        se = p[f"{name}_se"]
        ax.fill_between(p["minute"], y - 2 * se, y + 2 * se, color=colour, alpha=0.15, linewidth=0)
        ax.plot(p["minute"], y, color=colour, linewidth=2.2, label=f"{label} ({int(p[f'{name}_n'][0]):,})")
        at0, at30 = y[p["minute"] == 0].iloc[0], y.iloc[-1]
        if name != "neutral":
            share = at0 / at30 if at30 else float("nan")
            ax.annotate(f"{at30:+.3f}%", (30, at30), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK_2)
            ax.annotate(f"{share:.0%} of the move\nhappened before publication", (0, at0),
                        xytext=(-150, 22) if name == "positive" else (40, 45), textcoords="offset points", fontsize=8.5, color=INK_2,
                        arrowprops={"arrowstyle": "-", "color": "#c3c2b7"})
    ax.axvline(0, color=INK, linewidth=1.2)
    ax.text(0.5, -0.145, "article published", fontsize=9, color=INK)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlim(-30, 34)
    style(ax, "", "minutes from publication of the Benzinga article", "stock move minus SPY since 30 min before (%)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="lower left")
    fig.suptitle("During trading hours, most of the price reaction comes before the Benzinga article appears",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Average path, 1-minute bars, 2016–2026, articles published at least 35 minutes after the open and before the close. "
             "Bands: ±2 standard errors. Strong = FinBERT tone above 0.8 or below −0.8.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(bottom=0.16)
    return save(fig, out, "fig16_minute_reaction.png")


TIMING = config.OUTPUT_DIR / "timing"
PERIODS = {"dev": "2020–2023", "holdout": "2024–2025", "final_2026": "2026"}
WINDOW_NAMES = {"intraday explain": "−30 → +30 min", "intraday before": "−30 min → publication",
                "intraday after": "publication → +30 min", "intraday explain (no reaction articles)": "−30 → +30, no reaction articles"}


def tone_chart(timing: pd.DataFrame, out) -> str:
    """5-minute bars: headline tone vs the move before and after publication."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(timing))[::-1]
    ax.barh(y + 0.2, timing["auroc_strong_tone"], 0.38, color=ORANGE, label="strongly positive or negative headlines")
    ax.barh(y - 0.2, timing["auroc_all"], 0.38, color=BLUE, label="all headlines")
    for yi, a, s_ in zip(y, timing["auroc_all"], timing["auroc_strong_tone"]):
        ax.text(s_ + 0.001, yi + 0.2, f"{s_:.3f}", va="center", fontsize=8, color=INK_2)
        ax.text(a + 0.001, yi - 0.2, f"{a:.3f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, timing["window"])
    ax.set_xlim(0.49, 0.56)
    ax.axvline(0.5, color="#c3c2b7", linewidth=1, linestyle="--")
    style(ax, "Headline tone matches the move before publication", "AUROC (0.50 = unrelated)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    return save(fig, out, "fig15_intraday_timing.png")


def window_table() -> pd.DataFrame:
    """The ±30-minute window models (LightGBM, minus SPY) per period."""
    rows = []
    for mode, period in PERIODS.items():
        if not (TIMING / f"window_{mode}_comparisons.csv").exists():
            continue
        m = pd.read_csv(TIMING / f"window_{mode}_metrics.csv")
        c = pd.read_csv(TIMING / f"window_{mode}_comparisons.csv")
        m = m[(m["model"] == "lightgbm") & (m["target"] == "excess") & (m["task"] == "direction")]
        c = c[(c["model"] == "lightgbm") & (c["target"] == "excess") & (c["comparison"] == "news+embeddings")]
        for design, g in m.groupby("design"):
            v = g.set_index("features")["auroc"]
            gains = c[c["design"] == design].set_index("task")
            fmt = lambda t: f"{gains.loc[t, 'gain_pct']:+.1f}%" + (" ✓" if gains.loc[t, "real"] else "")
            rows.append({"window": WINDOW_NAMES.get(design, design), "period": period,
                         "direction AUROC": f"{v['price']:.3f} → {v['price+news+emb']:.3f}", "large move": fmt("large"), "size": fmt("size")})
    return pd.DataFrame(rows)


def write(out=None) -> str:
    """Write outputs/report/timing.md (Part B). Returns its path, or "" if the timing results are missing."""
    out = out or config.OUTPUT_DIR / "report"
    if not (TIMING / "minute_paths.csv").exists():
        return ""
    fig16 = reaction_chart(out)
    tone5 = pd.read_csv(TIMING / "tone_windows_5min.csv")
    fig15 = tone_chart(tone5, out)
    windows = window_table()
    windows.to_csv(out / "timing_window.csv", index=False)
    minute = pd.read_csv(TIMING / "minute_windows.csv")
    tone1 = minute[minute["events"].str.startswith("Benzinga")].pivot_table(
        index="window_min", columns="events", values="tone_auroc_strong", sort=False).round(3)
    tone1.index.name = "minutes from publication"
    lag = pd.read_csv(TIMING / "edgar_lag.csv", index_col=0)
    pct = lambda s: (100 * s).round(0).astype(int).astype(str) + "%"
    lag_view = pd.DataFrame({"matched": lag["matched"].astype(int), "Benzinga first": pct(lag["benzinga_first"]),
                             "within 10 min": pct(lag["within_10_min"]), "10-60 min": pct(lag["10_to_60_min"]),
                             "over 1 hour": pct(lag["over_1_hour"]), "median gap (min)": lag["median_min"].round(1)})
    lag_view.index.name = "SEC filing type"
    jumps = pd.read_csv(TIMING / "jump_timing.csv", index_col=0)
    note = jumps.loc["all", "note"]
    jumps = jumps.drop(index="all")[["events", "share"]]
    jumps["share"] = (100 * jumps["share"]).round(1).astype(str) + "%"
    jumps.index.name = "biggest 1-minute jump came"
    cont = pd.read_csv(TIMING / "continuation.csv").set_index("case")
    cont["move_continues"] = (100 * cont["move_continues"]).round(1).astype(str) + "%"
    cont = cont.rename(columns={"move_continues": "next 30 min continue the move",
                                "mean_next_30_min_in_earlier_direction_pct": "mean next-30-min move in that direction (%)"}).round(3)
    text = f"""# SentiMove, Part B: when do prices react to news?

Part A (`report.md`) asks whether news helps **predict** a stock's next move, using only what was known
at the time. Part B asks a different question: during trading hours, **when** does the price react to
an article, before or after it is published? Every analysis here looks at prices on both sides of the
article, so **none of it is a forecast**; it explains why intraday prediction fails.

Data: the Benzinga articles of Part A (relevance-filtered), SEC 8-K/6-K filings with acceptance times to
the second (15,942 filings, `data/edgar.py`), 5-minute bars, and 1-minute bars for the 100 stocks and SPY
(2016–2026, `data/minute_bars.py`). Run with `python run_timing.py`.

## B1. Around an article: the 30 minutes before and after (5-minute bars, models)

For each news burst during trading: the move from 30 minutes before publication to 30 minutes after
(minus SPY), with price features taken 30 minutes before, and the same news features as study 4.
LightGBM; price model → price + all news.

{markdown(windows.set_index(["window", "period"]))}

Around an article, news helps measure how big the move is (large moves +3–4% in 2020–2025, size about
+1.5–2%), but not its direction (AUROC 0.51–0.53), far weaker than the overnight close → open move (0.63).

## B2. Headline tone against the move before and after publication (5-minute bars)

![]({fig15})

{markdown(tone5.set_index("window").round(3))}

## B3. Minute by minute (1-minute bars)

![]({fig16})

On average, 80% (positive headlines) and 84% (negative headlines) of the move from 30 minutes before to
30 minutes after the article happens **before** it is published. Tone against the move in each window
(AUROC, strongly worded headlines):

{markdown(tone1)}

## B4. How late is Benzinga?

Each SEC filing (exact time) against the first Benzinga headline on the same event (same stock, matching
keywords; approximate):

{markdown(lag_view)}

For earnings, Benzinga usually publishes the company's press release minutes before the 8-K is filed. For
unscheduled news it is often minutes, and a quarter to a third of the time over an hour, behind. Too few
filings fall in trading hours (about 1–2 per stock per year) to model them directly.

For 1,839 big moves (over 1% within ±30 minutes), where the biggest 1-minute jump in the headline's
direction fell ({note}):

{markdown(jumps)}

**The delay is not fixed:** it varies by type of news and from story to story, so it cannot be corrected
by shifting timestamps. Some articles report a move rather than cause it ("shares see session lows").

## B5. What is still usable at publication

Starting a target at the price jump before the article would use information not available at that time
(look-ahead bias). What *is* known at publication is the move of the previous 30 minutes. Whether the
next 30 minutes continue it (moves over 0.5%):

{markdown(cont)}

When the headline confirms the move so far, it continues slightly (+0.06%); when it contradicts it, it
reverses slightly. Real, but far smaller than trading costs.

## Summary

During trading hours, most of the price reaction comes before the Benzinga article appears: the
information reaches the market first through other channels (the original press release, filings,
analyst notes, other traders), and Benzinga's delay is irregular. That is why the intraday prediction
studies find no direction signal, while overnight, when the market is closed as news arrives, the effect
of news is large and measurable (Part A, study 4).
"""
    (out / "timing.md").write_text(text)
    return str(out / "timing.md")


def summary_section() -> str:
    """The short Part B pointer at the end of the main report."""
    if not (TIMING / "minute_paths.csv").exists():
        return ""
    return """## Part B: when do prices react? (`timing.md`)

The timing analysis is kept separate because it looks at prices on both sides of each article, so it
explains rather than predicts. With 1-minute bars, 80–84% of the move around a trading-hours article
happens before the article is published; headline tone matches the move 1–5 minutes before publication
(AUROC 0.534 for strongly worded headlines) and hardly at all after (0.507). Benzinga's delay behind the
real event is irregular: it is first on earnings (press releases) but often minutes to hours behind on
other news (checked against SEC filing times). Full analysis: [`timing.md`](timing.md).
"""
