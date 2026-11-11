"""Training loop shared by the neural models (mlp.py, gru.py).

A model file only describes its network. This class does the rest, the same way for both:
  - inputs:   gaps filled with the training median, every feature put on one scale, extremes capped
  - holdback: the most recent 15% of training rows are not trained on; they decide when to stop
  - stopping: training ends when the holdback error has not improved for `patience` rounds, and the
              best round's weights are kept (early stopping, the main guard against overfitting)
  - seeds:    the whole thing is repeated with different random starts and the forecasts averaged,
              because one neural network run is noticeably luckier or unluckier than another
Rows passed to `fit` must be in time order (the training stage keeps them that way).

Some columns can be a price path rather than single numbers: `sequence_columns` lists them as
[[step-1 columns], [step-2 columns], ...] and the network receives them as a separate input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from sentimove.models.base import _clip

torch.set_num_threads(4)


class TorchModel:
    def __init__(self, task: str, build_net, seed: int, sequence_columns: list[list[str]] | None = None,
                 n_seeds: int = 3, max_epochs: int = 25, patience: int = 3, lr: float = 2e-3,
                 weight_decay: float = 1e-4, holdback: float = 0.15):
        self.task, self.build_net, self.seed = task, build_net, seed
        self.sequence_columns = sequence_columns or []
        self.n_seeds, self.max_epochs, self.patience = n_seeds, max_epochs, patience
        self.lr, self.weight_decay, self.holdback = lr, weight_decay, holdback

    # ------------------------------------------------------------ inputs
    def _split_columns(self, X: pd.DataFrame):
        seq = [c for step in self.sequence_columns for c in step]
        return [c for c in X.columns if c not in seq], seq

    def _tensors(self, X: pd.DataFrame, fit: bool = False):
        flat_cols, seq_cols = self._split_columns(X)
        if fit:
            self.scaler_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), FunctionTransformer(_clip))
            self.scaler_.fit(X[flat_cols])
        flat = torch.tensor(self.scaler_.transform(X[flat_cols]), dtype=torch.float32)
        if not seq_cols:
            return flat, None
        steps, width = len(self.sequence_columns), len(self.sequence_columns[0])
        seq = X[seq_cols].to_numpy(dtype=float).reshape(len(X), steps, width)
        if fit:
            self.seq_mean_ = np.nanmean(seq, axis=(0, 1))
            self.seq_std_ = np.nanstd(seq, axis=(0, 1)) + 1e-9
        seq = np.clip(np.nan_to_num((seq - self.seq_mean_) / self.seq_std_), -5, 5)     # a missing bar = an average bar
        return flat, torch.tensor(seq, dtype=torch.float32)

    # ------------------------------------------------------------ training
    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        target = torch.tensor(y if self.task == "direction" else np.log1p(y), dtype=torch.float32)
        flat, seq = self._tensors(X, fit=True)
        cut = int(len(X) * (1 - self.holdback))
        loss_fn = torch.nn.BCEWithLogitsLoss() if self.task == "direction" else torch.nn.MSELoss()
        batch = 1024 if cut > 20_000 else 128
        self.nets_, self.epochs_ = [], []
        for k in range(self.n_seeds):
            torch.manual_seed(self.seed + k)
            net = self.build_net(flat.shape[1])
            optimiser = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best, best_state, best_epoch, waited = np.inf, None, 0, 0
            for epoch in range(self.max_epochs):
                net.train()
                order = torch.randperm(cut)
                for i in range(0, cut, batch):
                    idx = order[i:i + batch]
                    if len(idx) < 2:                      # batch normalisation cannot work on a single row
                        continue
                    optimiser.zero_grad()
                    loss_fn(net(flat[idx], None if seq is None else seq[idx]), target[idx]).backward()
                    optimiser.step()
                net.eval()
                with torch.no_grad():
                    held = loss_fn(net(flat[cut:], None if seq is None else seq[cut:]), target[cut:]).item()
                if held < best - 1e-5:
                    best, best_epoch, waited = held, epoch + 1, 0
                    best_state = {k_: v.clone() for k_, v in net.state_dict().items()}
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
            net.load_state_dict(best_state)
            self.nets_.append(net.eval())
            self.epochs_.append(best_epoch)
        return self

    # ------------------------------------------------------------ forecasts
    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        flat, seq = self._tensors(X)
        with torch.no_grad():
            outs = [net(flat, seq) for net in self.nets_]
            if self.task == "direction":
                outs = [torch.sigmoid(o) for o in outs]
        return torch.stack(outs).mean(dim=0).numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        up = self._raw(X)
        return np.column_stack([1 - up, up])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.expm1(self._raw(X))
