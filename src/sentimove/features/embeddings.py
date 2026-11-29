"""FinBERT embeddings of every headline that belongs to a news event.

An embedding is FinBERT's internal description of a headline: 768 numbers, the average of its last
layer over the headline's words. Headlines with similar meaning get similar numbers. FinBERT is frozen
(no training). The news-value study averages them per event and squeezes them to a few numbers with PCA.

Output: config.EMBEDDINGS_DIR/chunk_XXXX.npz, each with `ids` (article ids) and `emb` (float16, n x 768).
Resumable: each chunk is saved as it finishes, and articles already embedded are skipped.
Uses PyTorch, so it must run in a process that never loads LightGBM (they crash together on a Mac).
"""

from __future__ import annotations

import time

import numpy as np

import config
from sentimove.features.finbert import clean, event_articles


def load_all() -> tuple[np.ndarray, np.ndarray]:
    """(ids, embeddings) of every saved chunk."""
    files = sorted(config.EMBEDDINGS_DIR.glob("chunk_*.npz"))
    if not files:
        raise SystemExit(f"No embeddings in {config.EMBEDDINGS_DIR}: run the 'embed' stage of build_data.py first")
    parts = [np.load(f) for f in files]
    return np.concatenate([p["ids"] for p in parts]), np.concatenate([p["emb"] for p in parts])


def run() -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    out = config.EMBEDDINGS_DIR
    out.mkdir(parents=True, exist_ok=True)
    articles = event_articles()
    done = set(np.concatenate([np.load(f)["ids"] for f in out.glob("chunk_*.npz")] or [np.array([], np.int64)]).tolist())
    todo = articles[~articles["id"].isin(done)].reset_index(drop=True)
    print(f"{len(articles):,} headlines in events, {len(done):,} done, {len(todo):,} to do", flush=True)
    if todo.empty:
        return
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
    model = AutoModel.from_pretrained(config.FINBERT_MODEL).to(device).eval()
    began, start_chunk = time.time(), len(list(out.glob("chunk_*.npz")))
    for c, i in enumerate(range(0, len(todo), config.EMBED_CHUNK)):
        part = todo.iloc[i:i + config.EMBED_CHUNK]
        texts = [clean(t) for t in part["headline"]]
        order = np.argsort([len(t) for t in texts])                 # similar lengths together = less padding
        emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            for b in range(0, len(texts), config.EMBED_BATCH):
                idx = order[b:b + config.EMBED_BATCH]
                tokens = tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                   max_length=config.EMBED_MAX_TOKENS, return_tensors="pt").to(device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).float()
                emb[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()     # mean over the words
        np.savez(out / f"chunk_{start_chunk + c:04d}.npz", ids=part["id"].to_numpy(np.int64), emb=emb.astype(np.float16))
        n = i + len(part)
        rate = n / (time.time() - began)
        print(f"  {n:,}/{len(todo):,} ({rate:.0f}/s, about {(len(todo) - n) / rate / 60:.0f} min left)", flush=True)
