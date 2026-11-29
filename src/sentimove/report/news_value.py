"""Study 3's part of the report: what the news adds beyond prices, in each test period.

Reads only the saved CSVs of studies/news_value.py (outputs/news_value*, one folder per test period),
so it runs in seconds and trains nothing. Writes three charts and their tables to outputs/report/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from sentimove.report.build import BLUE, INK, INK_2, MUTED, ORANGE, SURFACE, markdown, save, style

PERIODS = {"news_value": "2020–2023", "news_value_holdout": "2024–2025", "news_value_2026": "2026"}
MODELS = {"ridge": ("ridge", BLUE), "lightgbm": ("LightGBM", ORANGE)}
TASKS = {"size": "Size of the move", "large": "Large move (top 10%)", "direction": "Direction"}
NEWS = "price+content+emb"                      # price model + everything from the news
GAIN = "content+embeddings"                     # the comparison: NEWS vs price


def load() -> dict[str, dict[str, pd.DataFrame]]:
    """{period: {"metrics", "comparisons", "ranking"}} for the periods that have results."""
    out = {}
    for folder, label in PERIODS.items():
        d = config.OUTPUT_DIR / folder
        if (d / "comparisons.csv").exists():
            out[label] = {f: pd.read_csv(d / f"{f}.csv") for f in ("metrics", "comparisons", "ranking")}
    return out


def gain_table(data) -> pd.DataFrame:
    """Error removed by adding the news to the price model, % with a 95% range, per period / task / model."""
    rows = []
    for period, d in data.items():
        c = d["comparisons"]
        for _, r in c[c["comparison"] == GAIN].iterrows():
            scale = r["gain_pct"] / r["gain"] if r["gain"] else 0.0          # absolute gain -> % of the price model's error
            rows.append({"period": period, "task": r["task"], "model": r["model"], "gain_pct": r["gain_pct"],
                         "low_pct": r["low"] * scale, "high_pct": r["high"] * scale, "real": bool(r["real"]),
                         "worse": bool(r["p_holm"] < 0.05 and r["gain"] < 0)})
    return pd.DataFrame(rows)


def gain_chart(table: pd.DataFrame, out) -> str:
    """Small multiples, one per target: bars = gain per period, one per model; hollow = not significant."""
    periods = list(dict.fromkeys(table["period"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    width = 0.36
    for ax, (task, title) in zip(axes, TASKS.items()):
        part = table[table["task"] == task]
        for k, (model, (label, colour)) in enumerate(MODELS.items()):
            sub = part[part["model"] == model].set_index("period").reindex(periods)
            x = np.arange(len(periods)) + (k - 0.5) * width
            for xi, (_, r) in zip(x, sub.iterrows()):
                solid = r["real"] or r["worse"]
                ax.bar(xi, r["gain_pct"], width * 0.92, color=colour if solid else SURFACE, edgecolor=colour, linewidth=1.6,
                       label=label if xi == x[0] else None)
                ax.errorbar(xi, r["gain_pct"], yerr=[[r["gain_pct"] - r["low_pct"]], [r["high_pct"] - r["gain_pct"]]],
                            color=INK_2, linewidth=1, capsize=2.5)
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        ax.set_xticks(range(len(periods)), periods)
        style(ax, title, "test period", "error removed by the news (%)" if task == "size" else "")
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper left")
    fig.text(0.01, 0.01, "Filled bar = significant after the day-block bootstrap and Holm correction; hollow = could be luck. "
             "Whiskers: 95% range.", fontsize=8, color=MUTED)
    fig.suptitle("What the news adds to a strong price model: a small, steady gain for size and large moves, none for direction",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.subplots_adjust(bottom=0.2)
    return save(fig, out, "fig11_news_value_gain_by_period.png")


def direction_table(data) -> pd.DataFrame:
    rows = []
    for period, d in data.items():
        m = d["metrics"]
        for model in MODELS:
            pick = m[(m["task"] == "direction") & (m["model"] == model)].set_index("features")["auroc"]
            rows.append({"period": period, "model": model, "price": pick["price"], "price + news": pick[NEWS]})
    return pd.DataFrame(rows)


def direction_chart(table: pd.DataFrame, out) -> str:
    """LightGBM direction AUROC per period, price model vs price + news."""
    lgb = table[table["model"] == "lightgbm"]
    x = np.arange(len(lgb))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for column, colour, marker in [("price", BLUE, "o"), ("price + news", ORANGE, "s")]:
        ax.plot(x, lgb[column], color=colour, linewidth=2, marker=marker, markersize=8, label=column)
        ax.annotate(f"{lgb[column].iloc[-1]:.3f}", (x[-1], lgb[column].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK_2)
    ax.axhline(0.5, color="#c3c2b7", linewidth=1, linestyle="--")
    ax.text(x[0], 0.502, "coin flip", fontsize=8, color=MUTED)
    ax.set_xticks(x, lgb["period"])
    ax.set_xlim(-0.3, len(x) - 0.4)
    style(ax, "Direction (LightGBM): the edge from news fades and is gone by 2026", "test period", "AUROC (0.50 = coin flip)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2)
    return save(fig, out, "fig12_news_value_direction_by_period.png")


def ranking_table(data) -> pd.DataFrame:
    rows = []
    for period, d in data.items():
        r = d["ranking"]
        for features, label in [("price", "price"), (NEWS, "price + news")]:
            pick = r[(r["model"] == "lightgbm") & (r["features"] == features)].iloc[0]
            rows.append({"period": period, "features": label, "nights": int(pick["nights"]),
                         "before_cost_pct": pick["mean_pct"], "after_cost_pct": pick["mean_after_cost_pct"]})
    return pd.DataFrame(rows)


def ranking_chart(table: pd.DataFrame, out) -> str:
    """Nightly long/short return, before and after costs, price vs price + news (LightGBM)."""
    periods = list(dict.fromkeys(table["period"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    width = 0.36
    for ax, (column, title) in zip(axes, [("before_cost_pct", "Before trading costs"), ("after_cost_pct", "After 0.10% cost per leg")]):
        for k, (label, colour) in enumerate([("price", BLUE), ("price + news", ORANGE)]):
            sub = table[table["features"] == label].set_index("period").reindex(periods)
            x = np.arange(len(periods)) + (k - 0.5) * width
            ax.bar(x, sub[column], width * 0.92, color=colour, label=label)
            for xi, v in zip(x, sub[column]):
                ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                            ha="center", fontsize=8, color=INK_2)
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        ax.set_xticks(range(len(periods)), periods)
        style(ax, title, "test period", "average return per night (%)" if column == "before_cost_pct" else "")
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right")
    fig.suptitle("Nightly long/short (LightGBM): the news added profit until 2025 but not in 2026; after costs almost nothing is left",
                 x=0.01, ha="left", fontsize=12, color=INK)
    return save(fig, out, "fig13_news_value_ranking.png")


def section(out) -> str:
    """Markdown for study 3, or a short note if its results are not there yet."""
    data = load()
    if not data:
        return "## 10. Third study: what the news adds beyond prices\n\nNot run yet (`python run_news_value.py`).\n"
    gains, direction, rank = gain_table(data), direction_table(data), ranking_table(data)
    gains.round(2).to_csv(out / "news_value_gain_by_period.csv", index=False)
    direction.round(4).to_csv(out / "news_value_direction_by_period.csv", index=False)
    rank.round(3).to_csv(out / "news_value_ranking.csv", index=False)
    fig_gain, fig_dir, fig_rank = gain_chart(gains, out), direction_chart(direction, out), ranking_chart(rank, out)
    shown = gains.assign(result=gains["gain_pct"].round(1).astype(str) + "%"
                         + np.where(gains["real"], " (real)", np.where(gains["worse"], " (worse, real)", "")))
    shown = shown.pivot_table(index=["task", "model"], columns="period", values="result", aggfunc="first")[list(dict.fromkeys(gains["period"]))]
    shown = shown.reindex([(t, m) for t in TASKS for m in MODELS])
    events = {p: int(d["metrics"]["n"].max()) for p, d in data.items()}
    counts = ", ".join(f"{p}: {n:,}" for p, n in events.items())
    return f"""## 10. Third study: what the news adds beyond prices

The overnight question of section 9, asked against a stronger price model (study 2's context plus daily
market features: momentum, RSI, moving averages, range, 52-week high, usual gap, earnings timing) and with
FinBERT embeddings of the headlines published by P. Ridge and LightGBM; each test period is predicted by
models trained only on earlier years. Test events: {counts}. The 2026 test was run once, on data downloaded
after the design was frozen.

![]({fig_gain})

Error removed by adding the news (word scores + embeddings) to the price model, in % of the price model's
error ("real" = significant after the day-block bootstrap and Holm correction):

{markdown(shown)}

![]({fig_dir})

![]({fig_rank})

The nightly long/short buys the top 20% of each night's events by predicted chance of going up and sells
the bottom 20%, measured on the move to the next open (nights with at least {config.NV_MIN_PER_NIGHT} events).
After-hours spreads are wider than the cost assumed, so even the profits before 2026 are optimistic.
"""
