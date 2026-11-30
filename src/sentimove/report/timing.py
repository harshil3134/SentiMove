"""Chart: the average price path around a Benzinga article, minute by minute (1-minute bars).

Reads outputs/timing/minute_paths.csv (studies/timing.reaction_paths) and writes
outputs/report/fig16_minute_reaction.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from sentimove.report.build import BLUE, INK, INK_2, MUTED, ORANGE, SURFACE, save, style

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


def section(out) -> str:
    """Markdown for section 12: when the price reacts to news during trading hours (1-minute bars)."""
    from sentimove.report.build import markdown
    d = config.OUTPUT_DIR / "timing"
    if not (d / "minute_paths.csv").exists():
        return ""
    fig = reaction_chart(out)
    windows = pd.read_csv(d / "minute_windows.csv")
    tone = windows[windows["events"].str.startswith("Benzinga")].pivot_table(
        index="window_min", columns="events", values="tone_auroc_strong", sort=False).round(3)
    tone.index.name = "window (minutes from publication)"
    lag = pd.read_csv(d / "edgar_lag.csv", index_col=0)
    lag_view = pd.DataFrame({"matched": lag["matched"].astype(int),
                             "Benzinga first": (100 * lag["benzinga_first"]).round(0).astype(int).astype(str) + "%",
                             "within 10 min": (100 * lag["within_10_min"]).round(0).astype(int).astype(str) + "%",
                             "10-60 min": (100 * lag["10_to_60_min"]).round(0).astype(int).astype(str) + "%",
                             "over 1 hour": (100 * lag["over_1_hour"]).round(0).astype(int).astype(str) + "%",
                             "median gap (min)": lag["median_min"].round(1)})
    lag_view.index.name = "SEC filing type"
    jumps = pd.read_csv(d / "jump_timing.csv", index_col=0)
    note = jumps.loc["all", "note"]
    jumps = jumps.drop(index="all")[["events", "share"]]
    jumps["share"] = (100 * jumps["share"]).round(1).astype(str) + "%"
    jumps.index.name = "biggest 1-minute jump came"
    cont = pd.read_csv(d / "continuation.csv").set_index("case")
    cont["move_continues"] = (100 * cont["move_continues"]).round(1).astype(str) + "%"
    cont = cont.rename(columns={"move_continues": "next 30 min continue the move",
                                "mean_next_30_min_in_earlier_direction_pct": "mean next-30-min move in that direction (%)"}).round(3)
    return f"""## 12. When does the price react? A minute-by-minute look (1-minute bars)

1-minute prices for the 100 stocks and SPY (2016–2026), around 88,638 Benzinga articles and 1,463 SEC
filings published during trading hours (at least 35 minutes after the open and before the close).

![]({fig})

On average, 80% (positive headlines) and 84% (negative headlines) of the move from 30 minutes before to
30 minutes after the article happens **before** it is published.

**Headline tone against the move in each window** (AUROC for strongly worded headlines; 0.50 = unrelated):

{markdown(tone)}

The tone matches the move 1–5 minutes before publication best, and hardly at all afterwards.

### How late is Benzinga?

Two checks, both approximate. First, each SEC filing (exact time) against the first Benzinga headline on
the same event (same stock, matching keywords):

{markdown(lag_view)}

For earnings, Benzinga usually publishes the company's press release minutes before the 8-K is filed. For
unscheduled news (executive changes, deals, guidance) it is often minutes, and a quarter to a third of the
time over an hour, behind.

Second, for 1,839 big moves (over 1% within ±30 minutes, the biggest 1-minute jump in the headline's
direction), where that jump fell relative to the article ({note}):

{markdown(jumps)}

**The delay is not fixed:** it varies by type of news and from story to story, so timestamps cannot be
corrected by a constant shift. Some articles also report a move rather than cause it ("shares see session
lows").

### What can still be used at publication

Starting the target at the price jump before the article would use information not available at that time
(look-ahead bias), so it can only *explain* jumps, not forecast them. What is known at publication is the
move of the previous 30 minutes. Whether the next 30 minutes continue it (moves over 0.5%):

{markdown(cont)}

When the headline confirms the move so far, it continues slightly (+0.06% on average); when it contradicts
it, it reverses slightly. Real but far smaller than trading costs, consistent with the intraday models
finding no tradeable direction signal.
"""
