"""FinBERT embeddings of every headline that belongs to a news event. Run with `python scripts/embed_headlines.py`.

An embedding is FinBERT's internal description of a headline: 768 numbers, the average of its last
layer over the headline's words. Headlines with similar meaning get similar numbers. FinBERT is
frozen (no training). Resumable: each chunk is saved as it finishes.

Output: data/processed/finbert_emb/chunk_XXXX.npz, each with `ids` and `emb` (float16, n x 768).
Runs in its own process: PyTorch and LightGBM must not share one on a Mac.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np

import config
from sentimove.finbert import clean, event_articles

# ------------------------------------------------------------------ settings
OUT = config.DATA_DIR / "processed" / "finbert_emb"
CHUNK = 5000
BATCH = 128
MAX_TOKENS = 64


def load_all() -> tuple[np.ndarray, np.ndarray]:
    """(ids, embeddings) of every saved chunk."""
    files = sorted(OUT.glob("chunk_*.npz"))
    if not files:
        return np.array([], dtype=np.int64), np.zeros((0, 768), dtype=np.float16)
    parts = [np.load(f) for f in files]
    return np.concatenate([p["ids"] for p in parts]), np.concatenate([p["emb"] for p in parts])


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    articles = event_articles()
    done = set(load_all()[0].tolist())
    todo = articles[~articles["id"].isin(done)].reset_index(drop=True)
    print(f"{len(articles):,} headlines in events, {len(done):,} done, {len(todo):,} to do", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
    model = AutoModel.from_pretrained(config.FINBERT_MODEL).to(device).eval()
    began, start_chunk = time.time(), len(list(OUT.glob("chunk_*.npz")))
    for c, i in enumerate(range(0, len(todo), CHUNK)):
        part = todo.iloc[i:i + CHUNK]
        texts = [clean(t) for t in part["headline"]]
        order = np.argsort([len(t) for t in texts])
        emb = np.zeros((len(texts), 768), dtype=np.float32)
        with torch.no_grad():
            for b in range(0, len(texts), BATCH):
                idx = order[b:b + BATCH]
                tokens = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                                   return_tensors="pt").to(device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).float()
                emb[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()     # mean over the words
        np.savez(OUT / f"chunk_{start_chunk + c:04d}.npz", ids=part["id"].to_numpy(np.int64), emb=emb.astype(np.float16))
        n = i + len(part)
        rate = n / (time.time() - began)
        print(f"  {n:,}/{len(todo):,} ({rate:.0f}/s, about {(len(todo) - n) / rate / 60:.0f} min left)", flush=True)


if __name__ == "__main__":
    main()
