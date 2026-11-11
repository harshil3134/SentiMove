import numpy as np
import pandas as pd
import pytest

from sentimove.compare import compare_all, day_block_bootstrap, holm
from sentimove.models import REGISTRY
from sentimove.models.base import TASKS, predict
from sentimove.train import fit_best, score_predictions, tuning_split


def make_rows(n=1500, seed=0):
    """`signal` drives both targets; `noise` drives neither."""
    rng = np.random.default_rng(seed)
    signal, noise = rng.normal(size=n), rng.normal(size=n)
    signal[::25] = np.nan                                             # models must cope with gaps
    clean = np.nan_to_num(signal)
    start = pd.Timestamp("2021-01-04 15:00", tz="UTC") + pd.to_timedelta(np.sort(rng.integers(0, 300, n)), unit="D")
    return pd.DataFrame({"clock_start": start, "signal": signal, "noise": noise,
                         "direction": (clean + rng.normal(0, 0.5, n) > 0).astype(float),
                         "magnitude": np.exp(0.8 * clean + rng.normal(0, 0.3, n)) * 0.3})


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("task", TASKS)
def test_every_model_learns_a_planted_signal(name, task):
    rows = make_rows()
    train, test = rows.iloc[:1100], rows.iloc[1100:]
    model, best = fit_best(REGISTRY[name], task, train, ["signal", "noise"], fraction=0.2, seed=0)
    assert best in REGISTRY[name].GRID
    out = predict(model, task, test[["signal", "noise"]])
    assert out.shape == (len(test),) and np.isfinite(out).all()
    if task == "direction":
        assert ((out > 0.5) == (test["direction"] == 1)).mean() > 0.75 and out.min() >= 0 and out.max() <= 1
    else:
        naive = np.abs(test["magnitude"] - train["magnitude"].median()).mean()
        assert np.abs(test["magnitude"] - out).mean() < 0.8 * naive and out.min() >= 0


def test_tuning_split_uses_the_most_recent_days():
    rows = make_rows(400)
    older, recent = tuning_split(rows, 0.25)
    assert older["clock_start"].max() < recent["clock_start"].min()
    assert 0.15 < len(recent) / len(rows) < 0.35


def test_bootstrap_separates_a_real_gain_from_noise():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(200), 20)
    real = day_block_bootstrap(rng.normal(0.05, 1, 4000), days, samples=1000, seed=0)
    none = day_block_bootstrap(rng.normal(0.0, 1, 4000), days, samples=1000, seed=0)
    assert real["p"] < 0.05 and real["low"] > 0
    assert none["p"] > 0.05 and none["low"] < 0 < none["high"]


def test_holm():
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert holm(np.array([0.9, 0.8])).max() <= 1.0


def test_compare_all_finds_the_useful_feature_set():
    rng = np.random.default_rng(2)
    n = 3000
    base = pd.DataFrame({"row": np.arange(n), "clock_start": pd.Timestamp("2022-01-03", tz="UTC") + pd.to_timedelta(np.arange(n) // 15, unit="D"),
                         "direction": rng.integers(0, 2, n).astype(float), "magnitude": rng.exponential(0.4, n), "year": 2022})
    def forecast(model, features, skill):
        p = np.clip(0.5 + skill * (base["direction"] - 0.5) + rng.normal(0, 0.02, n), 0.01, 0.99)
        return base.assign(task="direction", model=model, features=features, predicted=p)
    parts = [forecast("coin_flip", "none", 0.0), forecast("m", "context", 0.0), forecast("m", "context+content", 0.3),
             forecast("m", "context+reaction", 0.0), forecast("m", "all", 0.3)]
    table = compare_all(pd.concat(parts), samples=500, seed=0).set_index("comparison")
    assert table.loc["content, given context", "real"] and table.loc["content, given context and reaction", "real"]
    assert not table.loc["reaction, given context", "real"] and table.loc["vs baseline", "real"]
    assert len(score_predictions(pd.concat(parts))) == 5
