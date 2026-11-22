"""Fine-tune FinBERT on the overnight study's own targets. Run with `python scripts/finetune_finbert.py`.

Until now FinBERT was frozen: it gave a general "positive / negative" or a fixed embedding. Here all of
its weights are trained to answer our three questions from the headlines published by P:
  up     will the stock beat the market by the next open?            (yes / no)
  size   how big will that move be?                                   (log of the % move, scaled)
  large  will it be a top-10% move? (threshold from training rows)    (yes / no)
One shared FinBERT, three small outputs on top, trained together (the three losses are added).

Walk-forward, like everything else: for test year Y the model is trained only on events before Y
(minus a one-day purge), early-stopped on the last VALID_SHARE of those training dates, and then
scores the events of year Y. So every saved score is out-of-sample for its own row. That is what
lets news_value.py use these scores as features: the training rows of year Y carry scores made by
the models of earlier years, which never saw them. Years before YEARS[0] get no score (NaN).

Output: <folder>/year_YYYY.parquet (ticker, clock_start, ft_up, ft_size, ft_large) and summary.csv
with each year's validation loss per epoch and test scores. Resumable: finished years are skipped.
PyTorch only: runs in its own process (PyTorch and LightGBM must not share one on a Mac).

FINAL = True uses the 2026 copy of the study (scripts/build_2026.py) and adds the years up to 2026.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from sentimove.features import published_at
from sentimove.final_2026 import FINAL_DIR, FINAL_START, use_final_paths
from sentimove.finbert import clean
from sentimove.market_calendar import ET, to_ns
from sentimove.train import load_rows

# ------------------------------------------------------------------ settings
FINAL = False                       # True = 2026 copy of the study, years through 2026 (for the final test)
YEARS = [2018, 2019, 2020, 2021, 2022, 2023] + ([2024, 2025, 2026] if FINAL else [])
EPOCHS = 3                          # at most; the best epoch on the validation slice is kept
BATCH = 32
LR = 2e-5                           # FinBERT's own weights: small steps, so it keeps what it knows
HEAD_LR = 1e-3                      # the three new outputs start from scratch
WEIGHT_DECAY = 0.01
WARMUP = 0.1                        # share of steps with a rising learning rate
MAX_TOKENS = 96                     # headlines of one event joined together; longer is cut
VALID_SHARE = 0.1                   # most recent share of training dates, for early stopping
LARGE_PCT = 90
DROPOUT = 0.1
OUT = (FINAL_DIR if FINAL else config.DATA_DIR / "processed") / "finetune"
FT = ["ft_up", "ft_size", "ft_large"]


def event_texts(rows: pd.DataFrame) -> list[str]:
    """Headlines of each event published by P, oldest first, joined with " | " ("" = none)."""
    p = published_at(rows)
    texts = [""] * len(rows)
    for ticker, idx in rows.groupby("ticker").groups.items():
        news = pd.read_parquet(config.NEWS_DIR / f"{ticker}.parquet", columns=["id", "created_at", "headline"]).drop_duplicates("id")
        when = dict(zip(news["id"].to_numpy(), to_ns(news["created_at"])))
        head = dict(zip(news["id"].to_numpy(), news["headline"]))
        for i in rows.index.get_indexer(idx):
            ids = [int(a) for a in rows["article_ids"].iloc[i] if int(a) in when and when[int(a)] <= p[i]]
            ids.sort(key=when.get)
            texts[i] = " | ".join(clean(head[a]) for a in ids)
    return texts


def build_net(torch, name: str):
    from transformers import AutoModel

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(name)
            self.drop = torch.nn.Dropout(DROPOUT)
            self.head = torch.nn.Linear(self.encoder.config.hidden_size, 3)    # up, size, large

        def forward(self, ids, mask):
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float()
            return self.head(self.drop((hidden * m).sum(1) / m.sum(1)))       # mean over the words

    return Net()


def run_year(torch, tokenizer, year: int, rows: pd.DataFrame, tokens: list, device: str) -> dict:
    first = pd.Timestamp(f"{year}-01-01", tz=ET)
    has_text = np.array([len(t) > 0 for t in tokens])
    train_mask = (rows["clock_start"] < first - pd.Timedelta(days=1)).to_numpy() & has_text
    test_mask = ((rows["clock_start"] >= first) & (rows["clock_start"] < pd.Timestamp(f"{year + 1}-01-01", tz=ET))).to_numpy()
    days = rows.loc[train_mask, "clock_start"].dt.normalize()
    cut = np.sort(days.unique())[int(days.nunique() * (1 - VALID_SHARE))]
    valid_idx = np.flatnonzero(train_mask & (rows["clock_start"] >= cut).to_numpy())
    fit_idx = np.flatnonzero(train_mask & (rows["clock_start"] < cut).to_numpy())
    test_idx = np.flatnonzero(test_mask & has_text)

    # targets, scaled on the fitting rows only
    excess = rows["excess_to_open"].to_numpy()
    up = (excess > 0).astype(np.float32)
    log_size = np.log1p(np.abs(excess))
    mu, sd = log_size[fit_idx].mean(), log_size[fit_idx].std()
    size = ((log_size - mu) / sd).astype(np.float32)
    threshold = np.percentile(np.abs(excess[fit_idx]), LARGE_PCT)
    large = (np.abs(excess) > threshold).astype(np.float32)
    targets = np.stack([up, size, large], axis=1)

    torch.manual_seed(config.SEED)
    net = build_net(torch, config.FINBERT_MODEL).to(device)
    head_params = list(net.head.parameters())
    groups = [{"params": [p for p in net.encoder.parameters()], "lr": LR},
              {"params": head_params, "lr": HEAD_LR}]
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * int(np.ceil(len(fit_idx) / BATCH))
    warm = max(1, int(WARMUP * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    huber = torch.nn.HuberLoss(reduction="none")

    def batch(idx):
        padded = tokenizer.pad({"input_ids": [tokens[i] for i in idx]}, return_tensors="pt")
        return padded["input_ids"].to(device), padded["attention_mask"].to(device), torch.tensor(targets[idx]).to(device)

    def losses(out, y):
        return bce(out[:, 0], y[:, 0]) + huber(out[:, 1], y[:, 1]) + bce(out[:, 2], y[:, 2])

    def run_eval(idx):
        """(raw outputs, mean loss) for rows `idx`, in that order."""
        net.eval()
        order = idx[np.argsort([len(tokens[i]) for i in idx])]
        outs, total = {}, 0.0
        with torch.no_grad():
            for b in range(0, len(order), BATCH * 4):
                part = order[b:b + BATCH * 4]
                ids, mask, y = batch(part)
                out = net(ids, mask)
                total += losses(out, y).sum().item()
                for i, o in zip(part, out.float().cpu().numpy()):
                    outs[i] = o
        return np.stack([outs[i] for i in idx]), total / len(idx)

    rng = np.random.default_rng(config.SEED + year)
    best, best_state, history = np.inf, None, []
    began = time.time()
    for epoch in range(EPOCHS):
        net.train()
        order = rng.permutation(fit_idx)
        for start in range(0, len(fit_idx), BATCH):
            ids, mask, y = batch(order[start:start + BATCH])
            loss = losses(net(ids, mask), y).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        _, valid_loss = run_eval(valid_idx)
        history.append(round(valid_loss, 4))
        print(f"  {year} epoch {epoch + 1}: validation loss {valid_loss:.4f} ({(time.time() - began) / 60:.1f} min)", flush=True)
        if valid_loss < best:
            best, best_state = valid_loss, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            break                                             # got worse: stop, keep the best epoch
    net.load_state_dict(best_state)

    out, _ = run_eval(test_idx)
    scores = rows.loc[test_mask, ["ticker", "clock_start"]].reset_index(drop=True)
    scores[FT] = np.nan
    where = np.searchsorted(np.flatnonzero(test_mask), test_idx)
    scores.loc[where, "ft_up"] = 1 / (1 + np.exp(-out[:, 0]))
    scores.loc[where, "ft_size"] = np.expm1(out[:, 1] * sd + mu)
    scores.loc[where, "ft_large"] = 1 / (1 + np.exp(-out[:, 2]))
    scores.to_parquet(OUT / f"year_{year}.parquet", index=False)

    summary = {"year": year, "fit_rows": len(fit_idx), "valid_rows": len(valid_idx), "test_rows": len(test_idx),
               "valid_loss_by_epoch": history, "minutes": round((time.time() - began) / 60, 1)}
    if year < int(FINAL_START[:4]):                          # 2026 is the final test: its scores are not looked at here
        summary["test_auroc_up"] = roc_auc_score(up[test_idx], scores.loc[where, "ft_up"])
        summary["test_auroc_large"] = roc_auc_score((np.abs(excess[test_idx]) > threshold), scores.loc[where, "ft_large"])
        summary["test_mae_size"] = float(np.abs(np.abs(excess[test_idx]) - scores.loc[where, "ft_size"]).mean())
    return summary


def main():
    import torch
    from transformers import AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    if FINAL:
        use_final_paths()
        # Years up to 2023 were trained on the same earlier rows in the dev run: reuse those scores.
        for path in (config.DATA_DIR / "processed" / "finetune").glob("year_*.parquet"):
            if int(path.stem[5:]) < 2024 and not (OUT / path.name).exists():
                shutil.copy(path, OUT / path.name)
    rows = load_rows("overnight", holdout=FINAL)
    texts = event_texts(rows)
    tokenizer = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
    tokens = [tokenizer(t, truncation=True, max_length=MAX_TOKENS)["input_ids"] if t else [] for t in texts]
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(rows):,} overnight events, {np.mean([len(t) > 0 for t in texts]):.1%} with headlines by P, device {device}", flush=True)
    path = OUT / "summary.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    for year in YEARS:
        if (OUT / f"year_{year}.parquet").exists():
            print(f"  {year} already done", flush=True)
            continue
        summary = run_year(torch, tokenizer, year, rows, tokens, device)
        print(f"  {year}: {summary}", flush=True)
        done = pd.concat([done, pd.DataFrame([summary])], ignore_index=True)
        done.to_csv(path, index=False)


if __name__ == "__main__":
    main()
