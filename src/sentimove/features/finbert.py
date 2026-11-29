"""FinBERT scores for every article that belongs to a news event: headline, and summary when there is one.

FinBERT is used as a frozen scorer (no training here). Results are cached per article id in
FINBERT_PATH and saved after every chunk, so a stopped run carries on where it left off.
"""

from __future__ import annotations

import html
import time

import numpy as np
import pandas as pd

import config

COLUMNS = ["head_pos", "head_neg", "head_neu", "sum_pos", "sum_neg", "sum_neu"]


def clean(text) -> str:
    return html.unescape(text).strip() if isinstance(text, str) else ""


class FinbertScorer:
    def __init__(self, model_name: str, batch_size: int, max_tokens: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        self.batch_size, self.max_tokens = batch_size, max_tokens

    def __call__(self, texts: list[str]) -> np.ndarray:
        """Rows of (positive, negative, neutral) probabilities, in the order of `texts`."""
        order = np.argsort([len(t) for t in texts])                 # similar lengths together = less padding
        out = np.zeros((len(texts), 3), dtype=np.float32)
        wanted = [self.labels.index(name) for name in ("positive", "negative", "neutral")]
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                tokens = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                        max_length=self.max_tokens, return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**tokens).logits, dim=1).cpu().numpy()
                out[idx] = probs[:, wanted]
        return out


def score_articles(articles: pd.DataFrame, scorer) -> pd.DataFrame:
    """`articles` has id, headline, summary. Summary columns are NaN where the summary is blank."""
    heads = [clean(t) for t in articles["headline"]]
    sums = [clean(t) for t in articles["summary"]]
    out = pd.DataFrame(np.nan, index=articles["id"].to_numpy(), columns=COLUMNS, dtype="float64")
    out.index.name = "id"
    if heads:
        out[COLUMNS[:3]] = scorer(heads)
    has = np.array([len(s) > 0 for s in sums])
    if has.any():
        out.loc[has, COLUMNS[3:]] = scorer([s for s in sums if s])
    return out


def event_articles() -> pd.DataFrame:
    events = pd.read_parquet(config.EVENTS_PATH, columns=["ticker", "article_ids", "is_control"])
    events = events[~events["is_control"]]
    parts = []
    for ticker, group in events.groupby("ticker"):
        ids = np.unique(np.concatenate(group["article_ids"].to_list()))
        news = pd.read_parquet(config.NEWS_DIR / f"{ticker}.parquet", columns=["id", "headline", "summary"])
        parts.append(news[news["id"].isin(ids)])
    return pd.concat(parts).drop_duplicates("id").reset_index(drop=True)


def run() -> pd.DataFrame:
    articles = event_articles()
    done = pd.read_parquet(config.FINBERT_PATH) if config.FINBERT_PATH.exists() else pd.DataFrame(columns=COLUMNS)
    todo = articles[~articles["id"].isin(done.index)]
    print(f"{len(articles):,} articles in events, {len(done):,} already scored, {len(todo):,} to do")
    if todo.empty:
        return done
    scorer = FinbertScorer(config.FINBERT_MODEL, config.FINBERT_BATCH)
    print(f"device: {scorer.device}, labels: {scorer.labels}")
    began = time.time()
    for i in range(0, len(todo), config.FINBERT_CHUNK):
        done = pd.concat([done, score_articles(todo.iloc[i:i + config.FINBERT_CHUNK], scorer)])
        done.index.name = "id"
        done.to_parquet(config.FINBERT_PATH)
        n = min(i + config.FINBERT_CHUNK, len(todo))
        rate = n / (time.time() - began)
        print(f"  {n:,}/{len(todo):,} articles, {rate:.0f}/s, about {(len(todo) - n) / rate / 60:.0f} min left", flush=True)
    return done
