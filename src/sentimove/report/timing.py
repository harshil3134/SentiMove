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
