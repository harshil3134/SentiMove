"""The overnight study's part of the report: development (2020-2023 walk-forward) next to the
one-time holdout (2024-2025).

Overnight study: news published outside trading hours; target = the stock's move from its last price
at publication to the next open, minus the market's move over the same window. Features stop at
publication (context + only the articles already out by then), so there is no reaction group.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from sentimove.evaluation.metrics import direction_scores
from sentimove.features.build import CONTENT_AT_PUBLICATION, CONTEXT
from sentimove.report.build import BLUE, INK, INK_2, ORANGE, SURFACE, MODEL_ORDER, SESSION_LABEL, markdown, save, style

SETS = ["context", "context+content"]
SET_COLOUR = {"context": BLUE, "context+content": ORANGE}
SET_LABEL = {"context": "context only", "context+content": "+ news content"}
PERIODS = {"dev": "Development, walk-forward 2020–2023", "holdout": "Holdout 2024–2025 (run once)"}


def _dot_panels(side: pd.DataFrame, models, column, xlabel, title, out, name, reference=None, scale=None):
    """Two panels (development, holdout); one row per model; one dot per feature set."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharex=True, sharey=True)
    y = np.arange(len(models))
    for ax, (period, label) in zip(axes, PERIODS.items()):
        for k, feature_set in enumerate(SETS):
            values = np.array([side.loc[(m, feature_set), f"{column}_{period}"] for m in models])
            if scale is not None:
                values = scale[period](values)
            ax.scatter(values, y + (k - 0.5) * 0.22, s=60, color=SET_COLOUR[feature_set], label=SET_LABEL[feature_set],
                       zorder=3, edgecolor=SURFACE, linewidth=1.5)
        if reference is not None:
            ax.axvline(reference, color=INK, linewidth=1.2)
        ax.set_yticks(y, models)
        style(ax, label, xlabel)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, labelcolor=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    return save(fig, out, name)


def _decile_table(dev: pd.DataFrame, hold: pd.DataFrame) -> pd.DataFrame:
    """LightGBM (+ news content): how often the stock beat the market by the open, in the 10% of
    events the model was most bearish about, and in the 10% it was most bullish about."""
    rows = []
    for period, pred in (("development", dev), ("holdout", hold)):
        part = pred[(pred["task"] == "direction") & (pred["model"] == "lightgbm") & (pred["features"] == "context+content")]
        decile = pd.qcut(part["predicted"].rank(method="first"), 10, labels=False)
        rows.append({"period": period, "events": len(part), "beat market, most bearish 10%": round(part["direction"][decile == 0].mean(), 3),
                     "beat market, all events": round(part["direction"].mean(), 3),
                     "beat market, most bullish 10%": round(part["direction"][decile == 9].mean(), 3)})
    return pd.DataFrame(rows).set_index("period")


def _by_session(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for session, group in pred.groupby("session"):
        row = {"session": SESSION_LABEL[session]}
        for feature_set in SETS:
            d = group[(group["task"] == "direction") & (group["model"] == "lightgbm") & (group["features"] == feature_set)]
            row[f"AUROC, {SET_LABEL[feature_set]}"] = round(direction_scores(d["direction"].to_numpy(), d["predicted"].to_numpy())["auroc"], 3)
        s = group[(group["task"] == "size") & (group["model"] == "lightgbm") & (group["features"] == "context+content")]
        b = group[(group["task"] == "size") & (group["model"] == "stock_session_median")]
        row["events"] = len(s)
        row["size error"] = round(np.abs(s["magnitude"] - s["predicted"]).mean(), 4)
        row["baseline error"] = round(np.abs(b["magnitude"] - b["predicted"]).mean(), 4)
        rows.append(row)
    return pd.DataFrame(rows).set_index("session")


def _importance(out) -> tuple[str, pd.DataFrame]:
    """One LightGBM per target, trained on development rows before the last test year (as in figure 7)."""
    from sentimove.models import load
    from sentimove.studies.train import load_rows

    train = load_rows("overnight", config.TRAIN_TICKERS)
    train = train[train["clock_start"] < pd.Timestamp(f"{max(config.TEST_YEARS)}-01-01", tz="UTC")]
    columns = CONTEXT + CONTENT_AT_PUBLICATION
    group = {**{c: "context" for c in CONTEXT}, **{c: "content" for c in CONTENT_AT_PUBLICATION}}
    colour = {"context": BLUE, "content": ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    shares = {}
    for ax, (task, target, title) in zip(axes, [("direction", "direction", "Direction"), ("size", "magnitude", "Size of the move")]):
        model = load("lightgbm").make(task, {"n_estimators": 400, "num_leaves": 15}, config.SEED).fit(train[columns], train[target])
        booster = model.booster_ if task == "direction" else model.regressor_.booster_
        gain = pd.Series(booster.feature_importance(importance_type="gain"), index=columns)
        gain = 100 * gain / gain.sum()
        shares[task] = gain
        top = gain.sort_values(ascending=False).head(15)[::-1]
        ax.barh(top.index, top.to_numpy(), color=[colour[group[c]] for c in top.index], height=0.7)
        for name, c in colour.items():
            ax.barh([top.index[0]], [0], color=c, label=f"{name} ({gain[[k for k, g in group.items() if g == name]].sum():.0f}% in total)")
        ax.legend(fontsize=8.5, frameon=False, loc="lower right", labelcolor=INK_2)
        style(ax, title, "share of the model's total improvement (%)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Overnight: what LightGBM uses (share of total gain, %; p_ = only articles already published)", x=0.01, ha="left", fontsize=12, color=INK)
    table = pd.DataFrame({f"{t}_share_of_gain_%": s.round(2) for t, s in shares.items()}).sort_values("direction_share_of_gain_%", ascending=False)
    return save(fig, out, "fig10_overnight_feature_importance.png"), table


def section(out) -> str:
    """Markdown for the overnight study, or a short note if its results are not there yet."""
    dev_dir, hold_dir = config.OUTPUT_DIR / "overnight", config.OUTPUT_DIR / "holdout_overnight"
    if not (hold_dir / "dev_vs_holdout.csv").exists():
        return "## 9. Second study: overnight news\n\nNot run yet (set `STUDY = \"overnight\"` in `config.py`).\n"
    side = pd.read_csv(hold_dir / "dev_vs_holdout.csv").set_index(["task", "model", "features"])
    models = [m for m in MODEL_ORDER if ("direction", m, "context") in side.index]
    direction, size = side.loc["direction"], side.loc["size"]
    base = {p: size.loc[("stock_session_median", "none"), f"mae_{p}"] for p in PERIODS}

    fig_dir = _dot_panels(direction, models, "auroc", "AUROC (0.50 = coin flip)",
                          "Overnight direction: the gain from news content in development shrinks in the holdout", out,
                          "fig8_overnight_direction.png", reference=0.5)
    fig_size = _dot_panels(size, models, "mae", "error removed vs baseline (%)",
                           "Overnight size of the move: news content helps in both periods", out, "fig9_overnight_size.png",
                           reference=0, scale={p: (lambda v, b=base[p]: 100 * (1 - v / b)) for p in PERIODS})

    scores = pd.DataFrame({
        f"{metric} {period}, {SET_LABEL[s]}": [side.loc[(task, m, s), f"{col}_{period}"] for m in models]
        for task, metric, col in [("direction", "AUROC", "auroc"), ("size", "error", "mae")]
        for period in ("dev", "holdout") for s in SETS}, index=pd.Index(models, name="model")).round(4)
    direction_scores_ = scores[[c for c in scores.columns if c.startswith("AUROC")]]
    size_scores = scores[[c for c in scores.columns if c.startswith("error")]]

    def content_gain(path):
        c = pd.read_csv(path)
        c = c[c["comparison"] == "content, given context"]
        result = c["gain_pct"].round(2).astype(str) + np.where(c["real"], " (real)", "")
        return c.assign(result=result).pivot(index="model", columns="task", values="result").reindex(models)
    gains = content_gain(dev_dir / "comparisons.csv").join(content_gain(hold_dir / "comparisons.csv"), lsuffix=" dev", rsuffix=" holdout")
    gains = gains[["direction dev", "direction holdout", "size dev", "size holdout"]]

    dev_pred, hold_pred = pd.read_parquet(dev_dir / "predictions.parquet"), pd.read_parquet(hold_dir / "predictions.parquet")
    deciles = _decile_table(dev_pred, hold_pred)
    sessions = _by_session(hold_pred)
    fig_imp, importance = _importance(out)
    for name, frame in [("overnight_scores", scores), ("overnight_content_gain", gains), ("overnight_deciles", deciles),
                        ("overnight_holdout_by_session", sessions), ("overnight_feature_importance", importance)]:
        frame.to_csv(out / f"{name}.csv")
    n_dev = dev_pred.drop_duplicates("row").shape[0]
    n_hold = hold_pred.drop_duplicates("row").shape[0]
    best = size.loc[("lightgbm", "context+content")]

    return f"""## 9. Second study: overnight news, publication to the next open

For news published outside trading hours (before the open, after the close, weekends), predict the stock's move
from its last price at publication to the next open, minus the market's move over the same window. Features stop
at publication: context, plus the content of only the articles already published by then (`p_` columns). There is
no reaction group, because nothing can trade on the open before it happens.
Events: {n_dev:,} in the development test years {config.TEST_YEARS[0]}–{config.TEST_YEARS[-1]}, and {n_hold:,} in the holdout
(2024–2025), which was run once after the design was fixed.

**In short:** what the news says helps predict **how big** the move to the open is, in development and in the holdout.
It does **not** reliably help with **which way**: the extra direction skill from news content seen in development
did not hold up in the holdout. The models still beat the coin flip on direction, mostly using price context.

### Direction

![]({fig_dir})

{markdown(direction_scores_)}

How often the stock beat the market by the open, sorted by LightGBM's forecast (with news content):

{markdown(deciles)}

### Size of the move

![]({fig_size})

Average error in percentage points (baseline: {base['dev']:.4f} in development, {base['holdout']:.4f} in the holdout).
LightGBM with news content: {best['mae_dev']:.4f} and {best['mae_holdout']:.4f}, i.e. {100 * (1 - best['mae_dev'] / base['dev']):.1f}% and
{100 * (1 - best['mae_holdout'] / base['holdout']):.1f}% below the baseline.

{markdown(size_scores)}

### What news content adds, given context

Share of error removed, in % (log loss for direction, average error for size). "(real)" = significant after the
Holm correction (day-block bootstrap, {config.BOOTSTRAP_SAMPLES:,} resamples).

{markdown(gains)}

### Holdout by session (LightGBM)

{markdown(sessions)}

### What the model uses

![]({fig_imp})

For size, whether an earnings article is already out (`p_is_earnings`) is the single strongest input: earnings
news is followed by much bigger moves to the open (development median 1.08% after the close and 0.77% before the
open, against 0.36% and 0.32% for other news). For direction, price context dominates
(`since_prev_close`: the move between the close and publication tends to partly reverse by the open).

### Two traps found and fixed during development

1. **Later headlines leaked in.** All articles between a close and the next open share one clock start, so they were
   merged into one event; 40% of overnight events contained articles published after the prediction time (median 6.4
   hours later). The first run gave an AUROC of 0.63. Fix: the `p_` content features use only articles already out.
2. **Stale prices looked like a signal.** A stock with no after-hours trade keeps its 16:00 price while the market
   moves; at the open it catches up, which looked predictable (context-only AUROC 0.60). Fix: the market's move is
   measured from the stock's last trade, not from publication. Context-only AUROC fell to 0.55.

### Limits of this study

- The remaining context skill comes mostly from a reversal of the move before the article, likely thin
  after-hours and pre-market prices snapping back.
- The move happens largely in thin after-hours and pre-market trading with wide spreads: this shows the news is
  informative about the opening price, not that it could be traded profitably.
- The development direction gain from content (0.6–0.7% of log loss, three models) was most likely too optimistic,
  which is what the holdout is for.
"""
