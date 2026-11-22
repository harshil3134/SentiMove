"""Embeddings of every headline that belongs to a news event. Run with `python scripts/embed_headlines.py`.

An embedding is a model's internal description of a headline: a list of numbers (768 for FinBERT,
1024 for Qwen3-Embedding). Headlines with similar meaning get similar numbers. The model is frozen
(no training). Resumable: each chunk is saved as it finishes. Pick the model in MODEL below.

Pooling = how one vector is made from the per-word vectors:
  "mean" average over the words (BERT-style models such as FinBERT)
  "last" the final word's vector (models trained that way, such as Qwen3-Embedding)

Output: data/processed/<folder>/chunk_XXXX.npz, each with `ids` and `emb` (float16).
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
MODELS = {                                     # name -> (Hugging Face id, pooling, output folder)
    "finbert": (config.FINBERT_MODEL, "mean", "finbert_emb"),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "last", "qwen3_06b_emb"),
}
MODEL = "finbert"
CHUNK = 5000
BATCH = 64
MAX_TOKENS = 64


def out_dir(model: str | None = None) -> Path:
    return config.DATA_DIR / "processed" / MODELS[model or MODEL][2]


def load_all(model: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(ids, embeddings) of every saved chunk of `model`."""
    files = sorted(out_dir(model).glob("chunk_*.npz"))
    if not files:
        raise SystemExit(f"No embeddings for {model or MODEL}: run scripts/embed_headlines.py with MODEL = {model or MODEL!r}")
    parts = [np.load(f) for f in files]
    return np.concatenate([p["ids"] for p in parts]), np.concatenate([p["emb"] for p in parts])


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    name, pooling, _ = MODELS[MODEL]
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    articles = event_articles()
    done = set(np.concatenate([np.load(f)["ids"] for f in out.glob("chunk_*.npz")] or [np.array([], np.int64)]).tolist())
    todo = articles[~articles["id"].isin(done)].reset_index(drop=True)
    print(f"{len(articles):,} headlines in events, {len(done):,} done, {len(todo):,} to do", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left" if pooling == "last" else "right")
    half = device == "mps" and pooling == "last"                  # big model in half precision; FinBERT as before (full)
    model = AutoModel.from_pretrained(name, dtype=torch.float16 if half else torch.float32).to(device).eval()
    size = model.config.hidden_size
    began, start_chunk = time.time(), len(list(out.glob("chunk_*.npz")))
    for c, i in enumerate(range(0, len(todo), CHUNK)):
        part = todo.iloc[i:i + CHUNK]
        texts = [clean(t) for t in part["headline"]]
        order = np.argsort([len(t) for t in texts])
        emb = np.zeros((len(texts), size), dtype=np.float32)
        with torch.no_grad():
            for b in range(0, len(texts), BATCH):
                idx = order[b:b + BATCH]
                tokens = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOKENS,
                                   return_tensors="pt").to(device)
                hidden = model(**tokens).last_hidden_state.float()
                if pooling == "last":                                  # left padding: the last position is the final word
                    vec = hidden[:, -1]
                else:
                    mask = tokens["attention_mask"].unsqueeze(-1).float()
                    vec = (hidden * mask).sum(1) / mask.sum(1)         # mean over the words
                emb[idx] = vec.cpu().numpy()
        np.savez(out / f"chunk_{start_chunk + c:04d}.npz", ids=part["id"].to_numpy(np.int64), emb=emb.astype(np.float16))
        n = i + len(part)
        rate = n / (time.time() - began)
        print(f"  {n:,}/{len(todo):,} ({rate:.0f}/s, about {(len(todo) - n) / rate / 60:.0f} min left)", flush=True)


if __name__ == "__main__":
    main()
