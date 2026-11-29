import numpy as np
import pandas as pd
import pytest

from sentimove.evaluation.compare import compare_all, day_block_bootstrap, holm
from sentimove.models import MODEL_FILES, NEURAL, load
from sentimove.models.base import TASKS, predict
from sentimove.features.build import SEQUENCE_STEPS
from sentimove.studies.train import fit_best, score_predictions, tuning_split


SEQ = [c for step in SEQUENCE_STEPS for c in step]


def make_rows(n=1500, seed=0):
    """`signal` drives both targets; `noise` drives neither."""
    rng = np.random.default_rng(seed)
    signal, noise = rng.normal(size=n), rng.normal(size=n)
    signal[::25] = np.nan                                             # models must cope with gaps
    clean = np.nan_to_num(signal)
    start = pd.Timestamp("2021-01-04 15:00", tz="UTC") + pd.to_timedelta(np.sort(rng.integers(0, 300, n)), unit="D")
    rows = pd.DataFrame({"clock_start": start, "signal": signal, "noise": noise,
                         "direction": (clean + rng.normal(0, 0.5, n) > 0).astype(float),
                         "magnitude": np.exp(0.8 * clean + rng.normal(0, 0.3, n)) * 0.3})
    path = pd.DataFrame(rng.normal(size=(n, len(SEQ))), columns=SEQ)      # a price path that means nothing
    path.iloc[::40, 3] = np.nan
    return pd.concat([rows, path], axis=1)


def check_planted_signal(name, task):
    module = load(name)
    rows = make_rows()
    train, test = rows.iloc[:1100], rows.iloc[1100:]
    columns = ["signal", "noise"] + getattr(module, "EXTRA_COLUMNS", [])
    model, best = fit_best(module, task, train, columns, fraction=0.2, seed=0)
    assert best in module.GRID
    out = predict(model, task, test[columns])
    assert out.shape == (len(test),) and np.isfinite(out).all()
    if task == "direction":
        assert ((out > 0.5) == (test["direction"] == 1)).mean() > 0.75 and out.min() >= 0 and out.max() <= 1
    else:
        naive = np.abs(test["magnitude"] - train["magnitude"].median()).mean()
        assert np.abs(test["magnitude"] - out).mean() < 0.8 * naive and out.min() >= 0


@pytest.mark.parametrize("name", sorted(m for m in MODEL_FILES if m != "lightgbm"))
@pytest.mark.parametrize("task", TASKS)
def test_every_model_learns_a_planted_signal(name, task):
    check_planted_signal(name, task)


def test_lightgbm_learns_a_planted_signal_in_its_own_process():
    """LightGBM and PyTorch cannot be loaded into one process on a Mac, so this check runs separately."""
    import subprocess
    import sys
    from pathlib import Path
    code = ("import sys; sys.path[:0] = ['src', '.', 'tests']\n"
            "from test_models import check_planted_signal\n"
            "[check_planted_signal('lightgbm', task) for task in ('direction', 'size')]\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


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


def test_gru_reads_the_price_path():
    """The answer is hidden in the path only (did the 12 bars drift up?), not in any ordinary feature."""
    rng = np.random.default_rng(3)
    n = 3000
    ret_cols = [step[0] for step in SEQUENCE_STEPS]
    rows = pd.DataFrame(rng.normal(size=(n, len(SEQ))), columns=SEQ)
    rows["noise"] = rng.normal(size=n)
    rows["direction"] = (rows[ret_cols].sum(axis=1) > 0).astype(float)
    train, test = rows.iloc[:2400], rows.iloc[2400:]
    columns = ["noise"] + SEQ
    gru_model = load("gru").make("direction", load("gru").GRID[0], 0).fit(train[columns], train["direction"])
    hit = ((predict(gru_model, "direction", test[columns]) > 0.5) == (test["direction"] == 1)).mean()
    assert hit > 0.85
    mlp_model = load("mlp").make("direction", load("mlp").GRID[0], 0).fit(train[["noise"]], train["direction"])
    blind = ((predict(mlp_model, "direction", test[["noise"]]) > 0.5) == (test["direction"] == 1)).mean()
    assert blind < 0.6


def test_neural_scaling_is_learned_from_training_rows_only():
    rows = make_rows(600)
    model = load("mlp").make("size", load("mlp").GRID[0], 0).fit(rows[["signal", "noise"]], rows["magnitude"])
    one = predict(model, "size", rows[["signal", "noise"]].iloc[:5])
    shifted = pd.concat([rows[["signal", "noise"]].iloc[:5], rows[["signal", "noise"]].iloc[5:] * 100])
    assert np.allclose(one, predict(model, "size", shifted)[:5], atol=1e-5)   # other rows do not change a forecast
    assert len(model.nets_) == 3 and all(e >= 1 for e in model.epochs_)


def test_report_tables():
    from sentimove.report.build import fade_table, markdown
    rows = pd.DataFrame({"kind": ["news"] * 3 + ["quiet"], "peak": [5.0, -4.0, 2.0, 1.0], "fade": [3.0, 1.0, 0.5, 0.2],
                         "ret_close": [2.0, -3.0, 1.5, 0.8]})
    table = fade_table(rows, ["kind"])
    assert table.loc["news", "events"] == 3 and table.loc["news", "median_peak"] == 4.0
    assert table.loc["news", "share_given_back"] == 0.25              # median of 0.6, 0.25, 0.25
    text = markdown(pd.DataFrame({"events": [12345.0]}, index=pd.Index([2021], name="year")))
    assert "| 2021 | 12,345 |" in text


def test_mlp_structure_follows_its_settings():
    import torch
    from sentimove.models.mlp import GRID, Block, Net
    plain = Net(10, [64, 32], norm=False, residual=False, dropout=0.2)
    deep = Net(10, [128, 128, 128], norm=True, residual=True, dropout=0.3)
    assert [b.skip for b in deep.blocks] == [False, True, True]            # the first layer changes width, so no skip
    assert sum(isinstance(m, torch.nn.BatchNorm1d) for m in deep.modules()) == 3
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in plain.modules())
    count = lambda net: sum(p.numel() for p in net.parameters())
    assert count(plain) == (10 * 64 + 64) + (64 * 32 + 32) + (32 + 1) and count(deep) > 10 * count(plain)
    x = torch.randn(7, 10)
    assert plain.eval()(x).shape == (7,) and deep.eval()(x).shape == (7,)
    assert GRID[0]["layers"] == [64, 32] and not GRID[0]["norm"]             # the original stays in the running


@pytest.mark.parametrize("setting", range(1, 4))
def test_every_mlp_setting_trains(setting):
    module = load("mlp")
    rows = make_rows(900)
    model = module.make("direction", module.GRID[setting], 0).fit(rows[["signal", "noise"]].iloc[:700], rows["direction"].iloc[:700])
    out = predict(model, "direction", rows[["signal", "noise"]].iloc[700:])
    assert ((out > 0.5) == (rows["direction"].iloc[700:] == 1)).mean() > 0.75


def test_overnight_study_rows_and_target(tmp_path, monkeypatch):
    import config
    from sentimove.studies.train import load_rows, study_feature_sets
    table = pd.DataFrame({
        "clock_start": pd.to_datetime(["2022-03-01 14:30", "2022-03-01 16:00", "2022-03-02 14:30", "2022-03-02 14:30", "2025-01-03 14:30"], utc=True),
        "session": ["pre", "regular", "after", "after", "pre"], "is_control": [False, False, False, True, False],
        "ticker": "XYZ", "excess_60": [0.1, 0.2, -0.3, 0.4, 0.5], "excess_to_open": [-1.5, 0.7, 2.0, 3.0, 1.0]})
    path = tmp_path / "features.parquet"
    table.to_parquet(path)
    monkeypatch.setattr(config, "FEATURES_PATH", path)
    rows = load_rows("overnight")
    assert rows["session"].tolist() == ["pre", "after"]                      # no trading-hours news, no controls, no holdout
    assert rows["direction"].tolist() == [0.0, 1.0] and rows["magnitude"].tolist() == [1.5, 2.0]
    assert load_rows("intraday")["direction"].tolist() == [1.0, 1.0, 0.0]
    assert study_feature_sets("overnight") == ["context", "context+content"]  # no reaction features: they are the target


def test_compare_all_with_two_feature_sets():
    rng = np.random.default_rng(4)
    n = 2000
    base = pd.DataFrame({"row": np.arange(n), "clock_start": pd.Timestamp("2022-01-03", tz="UTC") + pd.to_timedelta(np.arange(n) // 10, unit="D"),
                         "direction": rng.integers(0, 2, n).astype(float), "magnitude": rng.exponential(0.4, n), "year": 2022})
    parts = [base.assign(task="direction", model=m, features=f, predicted=np.clip(0.5 + k * (base["direction"] - 0.5), 0.01, 0.99))
             for m, f, k in [("coin_flip", "none", 0.0), ("m", "context", 0.0), ("m", "context+content", 0.3)]]
    table = compare_all(pd.concat(parts), samples=300, seed=0)
    assert set(table["comparison"]) == {"vs baseline", "content, given context"}
    assert table.set_index("comparison").loc["content, given context", "real"]


def test_news_value_gain_table_converts_range_to_percent():
    from sentimove.report.news_value import gain_table
    comparisons = pd.DataFrame([{"task": "size", "model": "ridge", "comparison": "content+embeddings", "gain_pct": 2.0,
                                 "gain": 0.01, "low": 0.005, "high": 0.015, "p_holm": 0.01, "real": True},
                                {"task": "direction", "model": "ridge", "comparison": "content+embeddings", "gain_pct": -0.5,
                                 "gain": -0.002, "low": -0.003, "high": -0.001, "p_holm": 0.01, "real": False},
                                {"task": "size", "model": "ridge", "comparison": "content", "gain_pct": 9.0,
                                 "gain": 0.1, "low": 0.0, "high": 0.2, "p_holm": 0.5, "real": False}])
    table = gain_table({"2026": {"comparisons": comparisons}}).set_index("task")
    assert len(table) == 2                                           # only the news-vs-price comparison
    assert table.loc["size", "low_pct"] == pytest.approx(1.0) and table.loc["size", "high_pct"] == pytest.approx(3.0)
    assert table.loc["direction", "worse"] and not table.loc["direction", "real"]
