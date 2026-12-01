"""The tuning experiment's scores and write-up: outputs/tuning/ (metrics.csv, comparisons.csv, tuning.md,
fig17_tuning.png). Reads the forecasts written by studies/tuning.py.

Two kinds of comparison, both scored with the day-block bootstrap + Holm of the other studies:
  version   same model and features: tuned vs current, and each LightGBM input change vs tuned
  news      same model and version: price + all news vs price only (does tuning change the news gain?)
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentimove.report.build import BLUE, INK_2, MUTED, ORANGE, markdown, save, style
from sentimove.studies.news_value import score
from sentimove.studies.tuning import DESIGNS, OUT, VARIANTS

MODELS = ["ridge", "elastic_net", "lightgbm", "random_forest", "mlp"]
FULL = "price+news+emb"
DESIGN_LABEL = {"explain": "explain (close → open)", "forecast": "forecast (9:00 → open)"}


def load_forecasts() -> pd.DataFrame:
    files = sorted((OUT / "parts").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def scores(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, comparisons = [], []
    for design, part in preds.groupby("design"):
        tagged = part.assign(model=part["model"] + " [" + part["version"] + "]")
        m, c_news = score(tagged, [("news+embeddings", FULL, "price")])
        m[["model", "version"]] = m["model"].str.extract(r"(.+) \[(.+)\]")
        c_news[["model", "version"]] = c_news["model"].str.extract(r"(.+) \[(.+)\]")
        by_version = part.assign(model=part["model"] + " | " + part["features"], features=part["version"])
        compare = [("tuned vs current", "tuned", "current")] + [(f"{v} vs tuned", v, "tuned") for v in VARIANTS]
        _, c_ver = score(by_version, compare)
        c_ver[["model", "features"]] = c_ver["model"].str.split(" | ", expand=True, regex=False)
        metrics.append(m.assign(design=design))
        comparisons += [c_news.assign(design=design, kind="news"), c_ver.assign(design=design, kind="version")]
    return pd.concat(metrics, ignore_index=True), pd.concat(comparisons, ignore_index=True)


def _gain(c: pd.DataFrame, **match) -> str:
    row = c.loc[np.logical_and.reduce([c[k] == v for k, v in match.items()])]
    if row.empty:
        return ""
    r = row.iloc[0]
    return f"{r['gain_pct']:+.2f}%" + (" ✓" if r["real"] else "")


def model_table(m: pd.DataFrame, c: pd.DataFrame, design: str) -> pd.DataFrame:
    """Per model, all features: current vs tuned on the three tasks."""
    rows = []
    for model in MODELS:
        get = lambda task, version, col: m.loc[(m["design"] == design) & (m["model"] == model) & (m["task"] == task)
                                               & (m["version"] == version) & (m["features"] == FULL), col]
        if get("direction", "tuned", "auroc").empty:
            continue
        v = c[(c["kind"] == "version") & (c["design"] == design) & (c["model"] == model) & (c["features"] == FULL)]
        rows.append({"model": model,
                     "up/down AUROC": f"{get('direction', 'current', 'auroc').iloc[0]:.3f} → {get('direction', 'tuned', 'auroc').iloc[0]:.3f}",
                     "up/down log loss": _gain(v, task="direction", comparison="tuned vs current"),
                     "large-move AUROC": f"{get('large', 'current', 'auroc').iloc[0]:.3f} → {get('large', 'tuned', 'auroc').iloc[0]:.3f}",
                     "large log loss": _gain(v, task="large", comparison="tuned vs current"),
                     "size MAE": f"{get('size', 'current', 'mae').iloc[0]:.3f} → {get('size', 'tuned', 'mae').iloc[0]:.3f}",
                     "size gain": _gain(v, task="size", comparison="tuned vs current")})
    return pd.DataFrame(rows).set_index("model")


def news_table(m: pd.DataFrame, c: pd.DataFrame, design: str) -> pd.DataFrame:
    """Does tuning change how much news adds? Up/down AUROC, price only → price + all news."""
    rows = []
    for model in MODELS:
        for version in ("current", "tuned"):
            sel = m[(m["design"] == design) & (m["model"] == model) & (m["task"] == "direction") & (m["version"] == version)]
            if sel.empty:
                continue
            a = sel.set_index("features")["auroc"]
            n = c[(c["kind"] == "news") & (c["design"] == design) & (c["model"] == model) & (c["version"] == version)]
            rows.append({"model": model, "settings": version, "AUROC price → price + news": f"{a['price']:.3f} → {a[FULL]:.3f}",
                         "news gain, up/down": _gain(n, task="direction"), "news gain, large": _gain(n, task="large"),
                         "news gain, size": _gain(n, task="size")})
    return pd.DataFrame(rows).set_index(["model", "settings"])


def variant_table(m: pd.DataFrame, c: pd.DataFrame, design: str) -> pd.DataFrame:
    """LightGBM input changes, all features, against tuned LightGBM."""
    rows = []
    lg = m[(m["design"] == design) & (m["model"] == "lightgbm") & (m["features"] == FULL)]
    v = c[(c["kind"] == "version") & (c["design"] == design) & (c["model"] == "lightgbm") & (c["features"] == FULL)]
    for version in ["current", "tuned", *VARIANTS]:
        sel = lg[lg["version"] == version].set_index("task")
        if sel.empty:
            continue
        cmp = "tuned vs current" if version == "tuned" else f"{version} vs tuned"
        val = lambda task, col: f"{sel.loc[task, col]:.3f}" if task in sel.index else ""
        rows.append({"version": version, "up/down AUROC": val("direction", "auroc"), "vs tuned": _gain(v, task="direction", comparison=cmp) if version not in ("current", "tuned") else "",
                     "large AUROC": val("large", "auroc"), "vs tuned ": _gain(v, task="large", comparison=cmp) if version not in ("current", "tuned") else "",
                     "size MAE": val("size", "mae"), "vs tuned  ": _gain(v, task="size", comparison=cmp) if version not in ("current", "tuned") else ""})
    return pd.DataFrame(rows).set_index("version")


def settings_table() -> pd.DataFrame:
    """LightGBM settings the search chose (tuned, all features), per design and task, median over the 4 years."""
    s = pd.concat([pd.read_csv(f) for f in (OUT / "parts").glob("*_lightgbm_settings.csv")])
    s = s[(s["version"] == "tuned") & (s["features"] == FULL)]
    rows = []
    for (design, task), g in s.groupby(["design", "task"]):
        p = pd.DataFrame([json.loads(x) for x in g["settings"]])
        rows.append({"design": design, "task": task, "trees": int(g["trees"].median()),
                     "learning rate": round(p["learning_rate"].median(), 3), "leaves": int(p["num_leaves"].median()),
                     "min rows per leaf": int(p["min_child_samples"].median()),
                     "features per tree": round(p["colsample_bytree"].median(), 2),
                     "rows per tree": round(p["subsample"].median(), 2), "extra trees": f"{p['extra_trees'].mean():.0%}"})
    return pd.DataFrame(rows).set_index(["design", "task"])


def chart(m: pd.DataFrame, out) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, design in zip(axes, DESIGNS):
        sel = m[(m["design"] == design) & (m["task"] == "direction") & (m["features"] == FULL)]
        models = [x for x in MODELS if x in set(sel["model"])]
        y = np.arange(len(models))[::-1]
        cur = [sel[(sel["model"] == x) & (sel["version"] == "current")]["auroc"].iloc[0] for x in models]
        tun = [sel[(sel["model"] == x) & (sel["version"] == "tuned")]["auroc"].iloc[0] for x in models]
        ax.hlines(y, np.minimum(cur, tun), np.maximum(cur, tun), color="#c3c2b7", linewidth=2)
        ax.scatter(cur, y, s=60, color=BLUE, label="current settings", zorder=3)
        ax.scatter(tun, y, s=60, color=ORANGE, label="tuned (Optuna)", zorder=3)
        for yi, a, b in zip(y, cur, tun):
            ax.text(max(a, b) + 0.002, yi, f"{b - a:+.3f}", va="center", fontsize=8, color=INK_2)
        ax.set_yticks(y, models)
        style(ax, DESIGN_LABEL[design], "up/down AUROC, price + all news, 2020–2023")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left")
    fig.suptitle("Tuning changes up/down AUROC very little", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, "Walk-forward 2020–2023; settings chosen inside each training period (last 2 training years as validation).",
             fontsize=7.5, color=MUTED)
    fig.subplots_adjust(bottom=0.2, wspace=0.35)
    return save(fig, out, "fig17_tuning.png")


def write() -> str:
    preds = load_forecasts()
    m, c = scores(preds)
    m.to_csv(OUT / "metrics.csv", index=False)
    c.to_csv(OUT / "comparisons.csv", index=False)
    fig = chart(m, OUT)
    parts = [f"""# Hyperparameter tuning and LightGBM input changes (study 4, overnight)

Development years only: walk-forward 2020–2023. The 2024–2025 holdout and the 2026 test were already run
once with the current settings and are **not** used here (choosing settings by them would leak).

**How settings were chosen.** Inside each walk-forward fold, Optuna (TPE) searched each model's settings,
scoring each try by its loss on the last two *training* years (each predicted from the years before it).
The current setting was always the first try. LightGBM: 50 tries (learning rate, leaves, rows per leaf,
features and rows per tree, L1/L2, extra-trees, path smoothing, bins) with early stopping; random forest
and MLP 12, ridge and elastic net 15. The winner was refitted on the whole training period and scored on
the unseen test year. Gains below are in log loss (up/down, large move) or mean absolute error (size);
✓ = real after the day-block bootstrap and Holm correction.

![]({fig})

**Summary.** Tuning changes up/down AUROC by at most ±0.005 for most models, so the results of
studies 1–4 are not an artefact of under-tuned models. LightGBM was already close to its best (+0.002 on
both designs; small but real gains in log loss on the forecast design). The models whose small grids were
weakest gain most: random forest (large moves +2–2.6% log loss) and, on the forecast design, elastic net
(0.543 → 0.558, where its old grid shrank the news weights away). None of the LightGBM input changes beat
plain tuned LightGBM: ranking inputs within each morning and volatility-scaling the size target lose the
raw size information and hurt large-move and size forecasts by 2–7%; the stock as an input, recent-year
weighting and 16 or 64 embedding dimensions are within noise. After tuning, the news gain is unchanged on
the explain design (AUROC about 0.53 → 0.63 for every model) and still small on the forecast design.
"""]
    for design in DESIGNS:
        if design not in set(m["design"]):
            continue
        parts.append(f"## {DESIGN_LABEL[design]}\n\n### Current vs tuned, price + all news\n\n{markdown(model_table(m, c, design))}\n")
        parts.append(f"### Does tuning change what news adds?\n\n{markdown(news_table(m, c, design))}\n")
        if not variant_table(m, c, design).empty:
            parts.append(f"### LightGBM input changes (each with its own search; gains vs tuned LightGBM)\n\n{markdown(variant_table(m, c, design))}\n")
    parts.append(f"## Settings LightGBM chose (median over the four years)\n\n{markdown(settings_table())}\n")
    (OUT / "tuning.md").write_text("\n".join(parts))
    return str(OUT / "tuning.md")
