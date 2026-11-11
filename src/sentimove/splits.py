"""Walk-forward splits: train on everything before a test year, test on that year.

The last training day is dropped (a one-day purge) so no training target overlaps the test period;
every target ends by the close of the day its clock starts, so one day is enough.
"""

from __future__ import annotations

import pandas as pd

from sentimove.market_calendar import ET


def development_rows(table: pd.DataFrame, holdout_start: str) -> pd.DataFrame:
    """Rows before the holdout. Everything during development must go through this."""
    return table[table["clock_start"] < pd.Timestamp(holdout_start, tz=ET)]


def walk_forward(table: pd.DataFrame, test_years: list[int]):
    """Yield (year, train_index, test_index)."""
    start = table["clock_start"]
    for year in test_years:
        first, last = pd.Timestamp(f"{year}-01-01", tz=ET), pd.Timestamp(f"{year + 1}-01-01", tz=ET)
        train = table.index[start < first - pd.Timedelta(days=1)]
        test = table.index[(start >= first) & (start < last)]
        yield year, train, test


def holdout_split(table: pd.DataFrame, holdout_start: str):
    """Train on everything before the holdout (minus a one-day purge), test on the holdout.
    Yields one (label, train_index, test_index) so it can stand in for `walk_forward`."""
    first = pd.Timestamp(holdout_start, tz=ET)
    start = table["clock_start"]
    yield "holdout", table.index[start < first - pd.Timedelta(days=1)], table.index[start >= first]
