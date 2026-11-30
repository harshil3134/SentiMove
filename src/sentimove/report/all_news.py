"""Study 4's part of the report: the all-news design, where every prediction reads every relevant article.

Reads only the saved CSVs of studies/all_news.py (outputs/all_news_dev, _holdout, _final_2026) and writes
two charts and their tables to outputs/report/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from sentimove.report.build import BLUE, INK, INK_2, MUTED, ORANGE, SURFACE, markdown, save, style

PERIODS = {"all_news_dev": "2020–2023", "all_news_holdout": "2024–2025", "all_news_final_2026": "2026"}
DESIGNS = {"explain": "Explain: close → open", "forecast": "Forecast: 9:00 → open", "intraday": "Intraday: next 60 min"}
TARGETS = {"excess": "minus SPY", "beta": "minus beta × SPY", "raw": "raw move"}


def load() -> dict[str, dict[str, pd.DataFrame]]:
    out = {}
    for folder, label in PERIODS.items():
        d = config.OUTPUT_DIR / folder
        if (d / "metrics.csv").exists():
            out[label] = {f: pd.read_csv(d / f"{f}.csv") for f in ("metrics", "comparisons")}
    return out


def auroc_table(data, task: str) -> pd.DataFrame:
    """LightGBM AUROC, price model vs price + all news, per design, target and period."""
    rows = []
    for period, d in data.items():
        m = d["metrics"]
        m = m[(m["model"] == "lightgbm") & (m["rows"] == "all") & (m["task"] == task)]
        for (design, target), g in m.groupby(["design", "target"]):
            v = g.set_index("features")["auroc"]
            if "price" in v and "price+news+emb" in v:
                rows.append({"period": period, "design": design, "target": target, "price": v["price"], "price + news": v["price+news+emb"]})
    return pd.DataFrame(rows)


def gain_table(data) -> pd.DataFrame:
    rows = []
    for period, d in data.items():
        c = d["comparisons"]
        c = c[(c["comparison"] == "news+embeddings") & (c["rows"] == "all") & (c["model"] == "lightgbm")]
        for _, r in c.iterrows():
            rows.append({"period": period, "design": r["design"], "target": r["target"], "task": r["task"],
                         "gain_pct": r["gain_pct"], "real": bool(r["real"])})
    return pd.DataFrame(rows)


def direction_chart(table: pd.DataFrame, out) -> str:
    """Direction AUROC per period: price model (blue) vs price + all news (orange), one panel per design."""
    periods = list(PERIODS.values())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (design, title) in zip(axes, DESIGNS.items()):
        part = table[(table["design"] == design) & (table["target"] == "excess")].set_index("period").reindex(periods)
        x = np.arange(len(periods))
        for col, colour, marker in [("price", BLUE, "o"), ("price + news", ORANGE, "s")]:
            ax.plot(x, part[col], color=colour, linewidth=2, marker=marker, markersize=8, label=col)
        ax.axhline(0.5, color="#c3c2b7", linewidth=1, linestyle="--")
        ax.set_xticks(x, periods)
        ax.set_ylim(0.48, 0.66)
        style(ax, title, "test period", "direction AUROC (0.50 = coin flip)" if design == "explain" else "")
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right")
    fig.suptitle("With every relevant article, news explains the overnight move's direction; by 9:00 and during trading it adds little",
                 x=0.01, ha="left", fontsize=12, color=INK)
    return save(fig, out, "fig14_all_news_direction.png")


def timing_chart(timing: pd.DataFrame, out) -> str:
    """During trading hours: tone vs the move before and after publication."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(timing))[::-1]
    ax.barh(y + 0.2, timing["auroc_strong_tone"], 0.38, color=ORANGE, label="strongly positive or negative headlines")
    ax.barh(y - 0.2, timing["auroc_all"], 0.38, color=BLUE, label="all headlines")
    for yi, a, s in zip(y, timing["auroc_all"], timing["auroc_strong_tone"]):
        ax.text(s + 0.001, yi + 0.2, f"{s:.3f}", va="center", fontsize=8, color=INK_2)
        ax.text(a + 0.001, yi - 0.2, f"{a:.3f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, timing["window"])
    ax.set_xlim(0.49, 0.56)
    ax.axvline(0.5, color="#c3c2b7", linewidth=1, linestyle="--")
    style(ax, "Headline tone matches the move before publication", "AUROC (0.50 = unrelated)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    return save(fig, out, "fig15_intraday_timing.png")


def section(out) -> str:
    data = load()
    if not data:
        return "## 11. Fourth study: every relevant article\n\nNot run yet (`python run_all_news.py`).\n"
    direction, large, gains = auroc_table(data, "direction"), auroc_table(data, "large"), gain_table(data)
    direction.round(4).to_csv(out / "all_news_direction_auroc.csv", index=False)
    large.round(4).to_csv(out / "all_news_large_auroc.csv", index=False)
    gains.round(2).to_csv(out / "all_news_gain_by_period.csv", index=False)
    fig_dir = direction_chart(direction, out)
    timing_path = config.OUTPUT_DIR / "all_news_dev" / "intraday_timing.csv"
    timing = pd.read_csv(timing_path) if timing_path.exists() else None
    fig_time = timing_chart(timing, out) if timing is not None else None
    periods = list(PERIODS.values())

    def pivot(table, designs):
        t = table[table["design"].isin(designs)].copy()
        t["value"] = t["price"].map("{:.3f}".format) + " → " + t["price + news"].map("{:.3f}".format)
        t["design"] = t["design"].map(lambda d: DESIGNS.get(d, d))
        t["target"] = t["target"].map(TARGETS)
        return t.pivot_table(index=["design", "target"], columns="period", values="value", aggfunc="first").reindex(columns=periods)

    g = gains[gains["target"] == "excess"].copy()
    g["result"] = g["gain_pct"].map("{:+.1f}%".format) + np.where(g["real"], " ✓", "")
    g["design"] = g["design"].map(lambda d: DESIGNS.get(d, d))
    gain_view = g.pivot_table(index=["design", "task"], columns="period", values="result", aggfunc="first").reindex(columns=periods)
    timing_md = ""
    if timing is not None:
        timing_md = f"""
### During trading hours: why news does not predict the next hour

![]({fig_time})

{markdown(timing.set_index("window").round(3))}

Headline tone lines up best with the price move in the 30 minutes **before** the article was published,
and not at all with the hour after. Benzinga often reports an event (a press release, an analyst note) a
few minutes after it came out, and the market has reacted by then. Overnight, the market is closed when
the news arrives, so its effect is still ahead and can be measured.
"""
    window_md = window_section()
    return f"""## 11. Fourth study: every relevant article (the all-news design)

A hand check of the data showed that studies 2 and 3 read only the first headline after the close (99.5%
of overnight events), often one not about the company, while the target held the reaction to every later
headline. Study 4 reads every relevant article known at the moment of prediction, after a relevance
filter (company named or only this stock tagged; filler, round-ups and other companies' news removed).

- **Explain:** all news since the close; the move from the close to the open. It measures how much of the
  overnight move the news accounts for. It is not a forecast.
- **Forecast:** the same news, plus prices up to 9:00; the move from 9:00 to the open. An honest forecast.
- **Intraday:** each news burst during trading, plus the day's earlier news; the next 60 minutes.

LightGBM, trained only on earlier years. The 2024–2025 and 2026 runs repeat periods that studies 1–3 had
already used.

![]({fig_dir})

Direction AUROC, price model → price + all news:

{markdown(pivot(direction, ["explain", "explain (no reaction articles)", "forecast", "intraday"]))}

Large-move AUROC, price model → price + all news:

{markdown(pivot(large, ["explain", "forecast", "intraday"]))}

Error removed by adding the news (minus SPY; ✓ = significant after the day-block bootstrap and Holm):

{markdown(gain_view)}

- With every relevant article, news explains a far larger part of the overnight move than in study 3
  (direction AUROC about 0.63, against 0.58). This holds without articles that report the move itself,
  and is strongest when the market is removed with beta × SPY.
- By 9:00 am pre-market trading has absorbed most of it, so the forecast design gains little.
- 2026 is weaker: the news feed changed (39% of 2026 articles stamped at exactly :01 or :31 past the hour,
  against 6% in 2025, and twice as many stock-mornings with news).
{timing_md}
{window_md}"""


def window_section() -> str:
    """Intraday explain: the move from 30 minutes before publication to 30 minutes after (LightGBM)."""
    rows = []
    for folder, period in PERIODS.items():
        path = config.OUTPUT_DIR / folder / "window_comparisons.csv"
        if not path.exists():
            continue
        m = pd.read_csv(config.OUTPUT_DIR / folder / "window_metrics.csv")
        c = pd.read_csv(path)
        m = m[(m["model"] == "lightgbm") & (m["target"] == "excess") & (m["task"] == "direction")]
        c = c[(c["model"] == "lightgbm") & (c["target"] == "excess") & (c["comparison"] == "news+embeddings")]
        for design, g in m.groupby("design"):
            v = g.set_index("features")["auroc"]
            gains = c[c["design"] == design].set_index("task")
            fmt = lambda t: f"{gains.loc[t, 'gain_pct']:+.1f}%" + (" ✓" if gains.loc[t, "real"] else "")
            rows.append({"window": design, "period": period, "direction AUROC": f"{v['price']:.3f} → {v['price+news+emb']:.3f}",
                         "large move": fmt("large"), "size": fmt("size")})
    if not rows:
        return ""
    t = pd.DataFrame(rows)
    names = {"intraday explain": "−30 → +30 min", "intraday before": "−30 min → publication", "intraday after": "publication → +30 min",
             "intraday explain (no reaction articles)": "−30 → +30, no reaction articles"}
    t["window"] = t["window"].map(names)
    t.to_csv(config.OUTPUT_DIR / "report" / "all_news_window.csv", index=False)
    return f"""
### During trading hours: the window around publication

The same question as the overnight explain design, for news during trading: the move from 30 minutes
before publication to 30 minutes after (minus SPY), with price features taken 30 minutes before.

{markdown(t.set_index(["window", "period"]))}

Around an article, the news helps measure how big the move is (large moves +3–4% in 2020–2025, size
about +1.5–2%), but not its direction (AUROC 0.51–0.53), far weaker than overnight (0.63). With 5-minute
bars and Benzinga's timestamps, the reaction is mostly over, or happened earlier than the window.
"""
