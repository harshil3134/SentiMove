"""Helpers for notebooks/explore.ipynb: look up headlines, score any headline, see what the models
predicted, and ask "what if this event had a different headline?".

Development years only (before HOLDOUT_START). FinBERT for new text runs in a separate Python process,
because PyTorch and LightGBM in one process crash on a Mac (two copies of the OpenMP library).
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

import config
from sentimove.features.build import CONTENT, CONTENT_AT_PUBLICATION, CONTEXT, REACTION, content
from sentimove.features.sentiment import load_lm_words, score_headlines
from sentimove.evaluation.splits import development_rows

LM_WORDS = None
STUDY_COLUMNS = {
    "intraday": {"features": "all", "columns": CONTEXT + CONTENT + REACTION, "content": CONTENT, "prefix": ""},
    "overnight": {"features": "context+content", "columns": CONTEXT + CONTENT_AT_PUBLICATION, "content": CONTENT_AT_PUBLICATION, "prefix": "p_"},
}
SHOW = ["vader", "lm_tone", "fb_pos", "fb_neg", "fb_neu", "fb_tone"]


def lm_words() -> dict:
    global LM_WORDS
    if LM_WORDS is None:
        LM_WORDS = load_lm_words(config.LM_DICTIONARY)
    return LM_WORDS


def _types(scores: pd.DataFrame) -> pd.Series:
    flags = [c for c in scores.columns if c.startswith("is_")]
    return scores[flags].apply(lambda r: ", ".join(c[3:] for c in flags if r[c] > 0), axis=1)


# ------------------------------------------------------------------ real headlines
def load_articles() -> pd.DataFrame:
    """Every downloaded article before the holdout, one row per (stock, article)."""
    cutoff = pd.Timestamp(config.HOLDOUT_START, tz="UTC")
    parts = []
    for path in sorted(config.NEWS_DIR.glob("*.parquet")):
        part = pd.read_parquet(path, columns=["id", "created_at", "headline", "summary", "author", "symbols"])
        parts.append(part[part["created_at"] < cutoff].assign(ticker=path.stem))
    articles = pd.concat(parts, ignore_index=True)
    articles["time_et"] = articles["created_at"].dt.tz_convert("America/New_York")
    return articles


def scored_headlines(articles: pd.DataFrame) -> pd.DataFrame:
    """VADER, Loughran-McDonald, headline types, and FinBERT from the saved cache (FinBERT was run
    only on articles that belong to an event, so round-ups have no FinBERT score)."""
    scores = score_headlines(articles["headline"], lm_words())
    fb = pd.read_parquet(config.FINBERT_PATH).reindex(articles["id"].to_numpy())
    out = articles[["ticker", "time_et", "id", "headline"]].copy()
    out["vader"], out["lm_tone"] = scores["vader"].to_numpy(), scores["lm_tone"].round(3).to_numpy()
    out["fb_pos"], out["fb_neg"], out["fb_neu"] = fb["head_pos"].to_numpy(), fb["head_neg"].to_numpy(), fb["head_neu"].to_numpy()
    out["fb_tone"] = out["fb_pos"] - out["fb_neg"]
    out["types"] = _types(scores).to_numpy()
    return out.round({"fb_pos": 3, "fb_neg": 3, "fb_neu": 3, "fb_tone": 3})


# ------------------------------------------------------------------ any text
_FINBERT_CHILD = """
import json, sys
sys.path[:0] = {paths!r}
import config
from sentimove.features.finbert import FinbertScorer
texts = json.load(sys.stdin)
print(json.dumps(FinbertScorer(config.FINBERT_MODEL, config.FINBERT_BATCH)(texts).tolist()))
"""


def finbert(texts: list[str]) -> pd.DataFrame:
    """FinBERT (positive, negative, neutral) for any texts, run in a child process."""
    paths = [str(config.ROOT), str(config.ROOT / "src")] if hasattr(config, "ROOT") else sys.path[:2]
    result = subprocess.run([sys.executable, "-c", _FINBERT_CHILD.format(paths=paths)], input=json.dumps(list(texts)),
                            capture_output=True, text=True, check=True)
    probs = np.array(json.loads(result.stdout.strip().splitlines()[-1]))
    return pd.DataFrame(probs, columns=["fb_pos", "fb_neg", "fb_neu"])


def score_text(headlines: list[str]) -> pd.DataFrame:
    """All the sentiment scores the pipeline uses, for headlines you type."""
    scores = score_headlines(pd.Series(headlines), lm_words())
    out = pd.DataFrame({"headline": headlines, "vader": scores["vader"], "lm_tone": scores["lm_tone"].round(3),
                        "lm_pos": scores["lm_pos"], "lm_neg": scores["lm_neg"]})
    out = out.join(finbert(headlines))
    out["fb_tone"] = out["fb_pos"] - out["fb_neg"]
    out["types"] = _types(scores)
    return out.round(3)


# ------------------------------------------------------------------ what the models said
def model_forecasts(study: str = "intraday", model: str = "lightgbm") -> pd.DataFrame:
    """The saved out-of-sample forecasts (walk-forward 2020-2023): each event was predicted by a model
    trained only on earlier years. One row per event, with its headlines."""
    from sentimove.studies.train import STUDIES, load_rows

    rows = load_rows(study, config.TRAIN_TICKERS)
    pred = pd.read_parquet(config.OUTPUT_DIR / STUDIES[study]["out"] / "predictions.parquet")
    pred = pred[(pred["model"] == model) & (pred["features"] == STUDY_COLUMNS[study]["features"])]
    wide = pred.pivot(index="row", columns="task", values="predicted").rename(columns={"direction": "p_up", "size": "predicted_size"})
    out = rows.loc[wide.index, ["ticker", "clock_start", "session", "article_ids", "direction", "magnitude"]].join(wide)
    out = out.rename(columns={"direction": "went_up", "magnitude": "actual_size"})
    out["start_et"] = out["clock_start"].dt.tz_convert("America/New_York")
    return out.round({"p_up": 3, "predicted_size": 3, "actual_size": 3})


def with_headlines(events: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    """Add the first headline of each event (and how many articles it merged)."""
    first = articles.drop_duplicates("id").set_index("id")["headline"]
    out = events.copy()
    out["headline"] = [first.get(ids[0], "") if len(ids) else "" for ids in out["article_ids"]]
    out["n_articles"] = out["article_ids"].map(len)
    return out


# ------------------------------------------------------------------ what if the headline were different?
class WhatIf:
    """One LightGBM per target, trained on development events before the last test year, so events in
    that year can be used for what-if questions without the model having seen them."""

    def __init__(self, study: str = "intraday"):
        from sentimove.models import load
        from sentimove.studies.train import load_rows

        self.study, spec = study, STUDY_COLUMNS[study]
        self.columns, self.content_columns, self.prefix = spec["columns"], spec["content"], spec["prefix"]
        rows = load_rows(study, config.TRAIN_TICKERS)
        self.last_year = max(config.TEST_YEARS)
        cut = pd.Timestamp(f"{self.last_year}-01-01", tz="UTC")
        train, self.events = rows[rows["clock_start"] < cut], rows[rows["clock_start"] >= cut].reset_index(drop=True)
        params = {"n_estimators": 400, "num_leaves": 15}
        self.direction = load("lightgbm").make("direction", params, config.SEED).fit(train[self.columns], train["direction"])
        self.size = load("lightgbm").make("size", params, config.SEED).fit(train[self.columns], train["magnitude"])
        print(f"{study}: trained on {len(train):,} events before {self.last_year}; {len(self.events):,} events in {self.last_year} to play with")

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"p_up": self.direction.predict_proba(features[self.columns])[:, 1],
                             "predicted_size": self.size.predict(features[self.columns])}, index=features.index)

    def swap(self, event: pd.Series, headlines: list[str]) -> pd.DataFrame:
        """Keep the event's timing and prices; replace its articles with one article per headline
        (each one tried on its own). First row = the real event."""
        fb = finbert(headlines)
        fb.index = -1 - np.arange(len(headlines))                     # fake article ids
        fb = fb.rename(columns={"fb_pos": "head_pos", "fb_neg": "head_neg", "fb_neu": "head_neu"})
        for c in ("sum_pos", "sum_neg", "sum_neu"):
            fb[c] = np.nan
        fake = pd.DataFrame({"id": fb.index, "headline": headlines, "summary": "", "author": "", "symbols": [[event["ticker"]]] * len(headlines)})
        rows = pd.DataFrame({"article_ids": [[i] for i in fb.index]})
        new = content(rows, fake, lm_words(), fb)
        new.insert(0, "n_articles", 1.0)
        new = new[CONTENT].add_prefix(self.prefix)
        variants = pd.DataFrame([event] * len(headlines)).reset_index(drop=True)
        variants[self.content_columns] = new.to_numpy()
        table = pd.concat([event.to_frame().T, variants], ignore_index=True)
        out = self.predict(table.astype({c: float for c in self.columns}))
        out.insert(0, "headline", ["(real articles)"] + list(headlines))
        out["vader"] = table[f"{self.prefix}vader"].to_numpy(float)
        out["fb_tone"] = table[f"{self.prefix}fb_tone"].to_numpy(float)
        return out.round(3)
