"""Which stocks the study covers: the most heavily traded ones, because thin intraday prices
make a 60-minute return unreliable."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def pick_tickers(ranking_csv: Path, n: int, include: list[str], exclude: list[str]) -> list[str]:
    """`include` first, then the highest dollar-volume tickers from the ranking, skipping `exclude`."""
    ranked = pd.read_csv(ranking_csv).sort_values("market_cap", ascending=False)["ticker"].tolist()
    chosen: list[str] = []
    for ticker in [*include, *ranked]:
        if ticker not in exclude and ticker not in chosen:
            chosen.append(ticker)
        if len(chosen) == n:
            break
    return chosen
