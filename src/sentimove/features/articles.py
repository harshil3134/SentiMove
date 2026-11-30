"""One table of every (ticker, article) pair with its relevance and its scores, for the all-news design.

The first design only scored articles that sat in an event at its clock start, so follow-up articles and
round-ups never got FinBERT scores or embeddings. The all-news design reads every relevant article, so:
  score_missing()  FinBERT scores + embeddings for relevant articles that lack them (PyTorch: own process)
  build()          the article table: relevance, VADER / LM / headline types, FinBERT, weights
                   -> config.ALL_NEWS_DIR / "articles.parquet"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from sentimove.features.finbert import clean
from sentimove.features.relevance import classify
from sentimove.features.sentiment import HEADLINE_TYPES, load_lm_words, score_headlines


def _pairs(columns=("id", "created_at", "headline", "summary", "symbols", "author")) -> pd.DataFrame:
    parts = []
    for path in sorted(config.NEWS_DIR.glob("*.parquet")):
        news = pd.read_parquet(path, columns=list(columns)).drop_duplicates("id")
        news = news[news["created_at"] >= pd.Timestamp(config.STUDY_START, tz="UTC")]
        parts.append(pd.concat([news.assign(ticker=path.stem), classify(news, path.stem)], axis=1))
    return pd.concat(parts, ignore_index=True)


def score_missing() -> int:
    """FinBERT scores (appended to config.FINBERT_PATH) and embeddings (a new chunk in config.EMBEDDINGS_DIR)
    for every relevant article that has neither yet. Returns how many were scored."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from sentimove.features.embeddings import load_all
    from sentimove.features.finbert import FinbertScorer, score_articles

    pairs = _pairs()
    relevant = pairs[pairs["relevant"]].drop_duplicates("id")
    scored = pd.read_parquet(config.FINBERT_PATH)
    embedded = set(load_all()[0].tolist())
    todo = relevant[~relevant["id"].isin(scored.index) | ~relevant["id"].isin(embedded)].reset_index(drop=True)
    print(f"  {len(relevant):,} relevant articles, {len(todo):,} need FinBERT scores or embeddings", flush=True)
    if todo.empty:
        return 0
    fresh = score_articles(todo, FinbertScorer(config.FINBERT_MODEL, config.FINBERT_BATCH))
    pd.concat([scored[~scored.index.isin(fresh.index)], fresh]).to_parquet(config.FINBERT_PATH)
    print("  FinBERT scores saved", flush=True)

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
    model = AutoModel.from_pretrained(config.FINBERT_MODEL).to(device).eval()
    start = len(list(config.EMBEDDINGS_DIR.glob("chunk_*.npz")))
    for c, i in enumerate(range(0, len(todo), config.EMBED_CHUNK)):              # same recipe as features/embeddings.py
        part = todo.iloc[i:i + config.EMBED_CHUNK]
        texts = [clean(t) for t in part["headline"]]
        order = np.argsort([len(t) for t in texts])
        emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            for b in range(0, len(texts), config.EMBED_BATCH):
                idx = order[b:b + config.EMBED_BATCH]
                tokens = tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                   max_length=config.EMBED_MAX_TOKENS, return_tensors="pt").to(device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).float()
                emb[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
        np.savez(config.EMBEDDINGS_DIR / f"chunk_{start + c:04d}.npz", ids=part["id"].to_numpy(np.int64), emb=emb.astype(np.float16))
        print(f"  embedded {i + len(part):,}/{len(todo):,}", flush=True)
    return len(todo)


def build() -> pd.DataFrame:
    """The article table (relevant articles only, plus counts of the rest per ticker are not kept)."""
    pairs = _pairs()
    keep = pairs[pairs["relevant"]].reset_index(drop=True)
    words = score_headlines(keep["headline"], load_lm_words(config.LM_DICTIONARY))
    fb = pd.read_parquet(config.FINBERT_PATH).reindex(keep["id"].to_numpy())
    table = pd.concat([keep[["ticker", "id", "created_at", "weight", "reactive"]], words.reset_index(drop=True)], axis=1)
    table["fb_tone"] = (fb["head_pos"] - fb["head_neg"]).to_numpy()
    table["fb_neutral"] = fb["head_neu"].to_numpy()
    table["has_summary"] = keep["summary"].map(clean).str.len().gt(0).astype(float).to_numpy()
    table["single"] = (keep["symbols"].map(len) <= 1).astype(float).to_numpy()
    table["is_newsdesk"] = keep["author"].fillna("").str.contains("newsdesk", case=False).astype(float).to_numpy()
    table = table.sort_values(["ticker", "created_at"]).reset_index(drop=True)
    out = config.ALL_NEWS_DIR / "articles.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    missing = table["fb_tone"].isna().mean()
    print(f"  {len(table):,} relevant (ticker, article) pairs -> {out}; FinBERT missing on {missing:.1%}", flush=True)
    return table


TYPE_COLUMNS = [f"is_{name}" for name in HEADLINE_TYPES]
