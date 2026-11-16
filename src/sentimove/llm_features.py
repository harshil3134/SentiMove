"""Event features from LLM headline scores (made by scripts/llm_score.py).

Each article has tone (-1..1), importance (0..1), new_info and mixed from each LLM. An event's features
summarise its articles: the intraday study uses every article up to the clock start; the overnight
study only the articles already published at P (as with CONTENT_AT_P), so no later headline leaks in.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from sentimove.features import published_at
from sentimove.market_calendar import to_ns

SOURCES = {"l20": "openai_gpt-oss-20b"}       # column prefix: score file (120b dropped after 1,320 headlines)
FIELDS = ["tone_mean", "tone_min", "tone_max", "imp_max", "imp_mean", "new_info_share", "mixed_any"]
LLM_COLUMNS = [f"{tag}_{field}" for tag in SOURCES for field in FIELDS]


def article_scores(tag: str) -> pd.DataFrame:
    """One row per (ticker, article_id) with this LLM's scores."""
    path = config.DATA_DIR / "processed" / "llm" / f"{SOURCES[tag]}.jsonl"
    items = [i for line in path.read_text().splitlines() for i in json.loads(line)["items"]]
    table = pd.DataFrame(items).drop_duplicates(["ticker", "article_id"])
    for column in ("tone", "importance"):
        table[column] = pd.to_numeric(table[column], errors="coerce").clip(-1 if column == "tone" else 0, 1)
    for column in ("new_info", "mixed"):
        table[column] = table[column].map(lambda v: float(v in (True, "true", "True", 1)))
    return table.set_index(["ticker", "article_id"])[["tone", "importance", "new_info", "mixed"]]


def event_features(rows: pd.DataFrame, at_publication: bool) -> pd.DataFrame:
    """LLM features for each row of `rows` (same order). NaN where none of its articles were scored."""
    pairs = rows[["ticker", "article_ids"]].reset_index(drop=True).explode("article_ids").dropna()
    pairs = pd.DataFrame({"row": pairs.index, "ticker": pairs["ticker"].to_numpy(), "article_id": pairs["article_ids"].astype("int64").to_numpy()})
    if at_publication:                                   # keep only articles already out at P
        created = pd.concat([pd.read_parquet(config.NEWS_DIR / f"{t}.parquet", columns=["id", "created_at"]).assign(ticker=t)
                             for t in rows["ticker"].unique()]).drop_duplicates(["ticker", "id"])
        created = created.set_index(["ticker", "id"])["created_at"]
        when = to_ns(created.reindex(list(zip(pairs["ticker"], pairs["article_id"]))).to_numpy())
        pairs = pairs[when <= published_at(rows.reset_index(drop=True))[pairs["row"].to_numpy()]]
    out = pd.DataFrame(index=range(len(rows)))
    for tag in SOURCES:
        joined = pairs.join(article_scores(tag), on=["ticker", "article_id"]).dropna(subset=["tone"])
        group = joined.groupby("row")
        part = pd.DataFrame({"tone_mean": group["tone"].mean(), "tone_min": group["tone"].min(), "tone_max": group["tone"].max(),
                             "imp_max": group["importance"].max(), "imp_mean": group["importance"].mean(),
                             "new_info_share": group["new_info"].mean(), "mixed_any": group["mixed"].max()})
        out = out.join(part.add_prefix(f"{tag}_"))
    return out[LLM_COLUMNS]
