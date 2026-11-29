# Agent guide: how to understand SentiMove, file by file

You are reading a research codebase. Your job is to understand it before changing anything.
Work through the files in the order below. After each step, write down in one or two sentences
what that file does and what it reads and writes. Do not run long jobs, download data, or rerun any
one-time test while you are learning the code.

## 0. What the project is (read first)

SentiMove asks whether the content of financial news helps predict how a stock moves after the news,
beyond what prices alone say. Data: Alpaca (Benzinga news with exact times, 5-minute price bars),
100 heavily traded US stocks plus SPY, 2016 to Nov 2026.

Three studies, same data:
1. **Intraday** (`run_intraday.py`): the 60-minute move after the clock starts (all news).
   Direction is a coin flip; size is predictable, mostly from timing and volatility.
2. **Overnight** (`run_overnight.py`): news outside trading hours, move from the last price at
   publication P to the next open, minus SPY over the same window.
3. **News value** (`run_news_value.py`, the main result): the overnight study with a stronger price
   baseline (daily market features) plus FinBERT embeddings, a large-move target and a nightly
   long/short ranking; tested on 2020-2023, the 2024-2025 holdout, and a one-time 2026 test.
   Answer: news reliably helps predict **size** and **large moves**, not **direction**; no trading
   edge after costs in 2026.

Read `README.md` and `docs/pipeline.md` first, then skim `notebooks/results.ipynb` (all results).

## 1. Entry points and settings (repository root)

| File | What to learn |
|---|---|
| `config.py` | Every shared setting, in eight labelled sections (folders, stocks and dates, Alpaca, events, features, testing, studies 1-2, study 3). No command-line arguments, by the owner's rule. |
| `build_data.py` | Builds all data: `test_pull -> download -> events -> finbert -> features -> embed`. `STEPS` at the top. |
| `run_intraday.py`, `run_overnight.py` | Studies 1 and 2: `train -> compare -> report` (`holdout` already done). `STUDY` and `STEPS` at the top. |
| `run_news_value.py` | Study 3. `MODE` = `dev` / `holdout` / `final_2026` at the top. |
| `build_2026.py` | Data for the one-time 2026 test: download, combine, then the same build steps on a copy. |

## 2. Getting the data (`src/sentimove/data/`)

| File | What to learn |
|---|---|
| `alpaca.py` | `AlpacaClient.news()` / `.bars()`: paging, rate limit, retries, a parquet cache per request. Keys come from `.env` and are never printed. |
| `test_pull.py` | The go / no-go check run before the big download. |
| `universe.py` | Which 100 stocks: `INCLUDE_TICKERS` first, then by dollar volume, minus `EXCLUDE_TICKERS`. |
| `download.py` | One news file and one bars file per ticker, in `data/news/` and `data/bars/`. |
| `calendar.py` | Trading days, open/close and half days, read from SPY's own bars. `clock_start()` holds the key timing rule. `to_ns()` is used everywhere because timestamps come back in mixed units. |
| `final_2026.py` | The 2026 test data: `download()`, `combine()` with 2016-2025, `use_final_paths()` points config at `data/final_2026/`. |

**Timing rule (the most important idea):** news during trading hours starts the clock at the next
5-minute bar; news before the open, after the close or on a weekend starts it at the next open.
No feature may use a price at or after the clock start.

## 3. Events and targets (`src/sentimove/events/`)

| File | What to learn |
|---|---|
| `build.py` | Drops round-up articles, merges articles on one stock into one event, adds one **control row** per event (a quiet time). `article_ids` = articles at the clock start; `n_followups` came later and is not a feature. |
| `targets.py` | What is predicted: `excess_60`, `direction`, `magnitude`, plus peak, fade, gap. All in percent, minus the market. |

## 4. Features (`src/sentimove/features/`, read slowly)

| File | What to learn |
|---|---|
| `sentiment.py` | VADER and Loughran-McDonald scores, headline-type flags. |
| `finbert.py` | Frozen FinBERT positive/negative/neutral per article, cached by id. `event_articles()` lists every headline in an event. |
| `build.py` | **The core file.** Column groups split at publication time P: `CONTEXT` (timing, attention, prices up to P), `CONTENT` (what the news says), `REACTION` (P to clock start). `CONTENT_AT_PUBLICATION` (`p_*` columns) uses only articles already published at P; the overnight studies must use it, never `CONTENT`. `overnight_target` lines up the stock's and SPY's windows. |
| `market.py` | Daily features for study 3 (`MARKET` list): momentum, RSI, moving averages, ATR, 52-week high, usual gap, earnings timing (from earnings headlines), the stock's usual news move. Only sessions closed by P. |
| `embeddings.py` | FinBERT embeddings (768 numbers, mean over words) of every event headline, saved in resumable chunks. |

## 5. Models and testing (`src/sentimove/models/`, `evaluation/`)

| File | What to learn |
|---|---|
| `models/base.py` | The shared shape of a model file: `NAME`, `FAMILY`, `GRID`, `make(task, params, seed)`; `predict()`. |
| `models/ridge.py`, `elastic_net.py`, `lightgbm_model.py`, `random_forest.py` | Linear and tree models. |
| `models/torch_base.py`, `mlp.py`, `gru.py` | Neural models and their shared training loop (early stopping, 3 seeds). |
| `models/__init__.py` | `load(name)` imports lazily. **PyTorch and LightGBM crash in one process on this Mac**: always kept apart. |
| `evaluation/splits.py` | `walk_forward` (train before a test year minus one day), `holdout_split`, `development_rows`. |
| `evaluation/baselines.py` | The naive forecasts every model must beat. |
| `evaluation/metrics.py` | AUROC, accuracy, log loss, MAE, skill. |
| `evaluation/compare.py` | Is a gain real? Day-block bootstrap (whole days resampled together) plus Holm correction. |

## 6. Studies (`src/sentimove/studies/`)

| File | What to learn |
|---|---|
| `train.py` | `STUDIES` (intraday / overnight), `load_rows()`, `fit_best()` (tune on the most recent 15% of training dates, refit on all), `split_plan()`, the walk-forward loop, `run(study)`. |
| `holdout.py` | One-time 2024-2025 test for studies 1-2. Refuses to run twice (`DONE` marker). |
| `news_value.py` | **Study 3.** Feature sets context only / price / +content / +emb / +content+emb; targets direction, size, large; `event_embeddings()` (headlines published by P), `squeeze()` (PCA fitted on training years only), `score()`, `ranking()`, `run(mode)`. |

## 7. Report (`src/sentimove/report/`)

| File | What to learn |
|---|---|
| `build.py` | Sections 1-8 (study 1) and assembly of `outputs/report/report.md`; style constants. |
| `overnight.py` | Section 9 (study 2, development vs holdout). |
| `news_value.py` | Section 10 (study 3): gain per test period, direction over time, nightly ranking. |
| `explore.py` | Helpers for the owner's exploration notebooks. |

## 8. Tests and results

- `tests/`: `test_events_targets.py` (clock-start rules, merging, controls), `test_features_splits.py`
  (no look-ahead, splits never overlap), `test_models.py` (models, bootstrap, Holm, report helpers),
  `test_alpaca.py` (client against a fake server), `test_universe_download.py`.
  Run with `source venv/bin/activate && pytest` (about 10 seconds, no network).
- `outputs/` (CSVs in git): `models/`, `holdout/` (study 1); `overnight/`, `holdout_overnight/`
  (study 2); `news_value/`, `news_value_holdout/`, `news_value_2026/` (study 3: `metrics.csv`,
  `comparisons.csv` with `gain_pct`, `p_holm`, `real`; `ranking.csv`); `report/` (charts, report.md).
- Side experiments (LLM scores, He 2023 replication, Qwen3, fine-tuned FinBERT) were removed from the
  code; the README has their results and git commit `2c88e11` has their code.

## Rules you must keep

- **Never rerun a one-time test.** The 2024-2025 holdout has been used (twice for study 3) and 2026
  once (`outputs/*/DONE`). Do not tune anything against them.
- **Never look past P.** A new overnight feature may use only articles published and bars closed by P.
- **Keep PyTorch and LightGBM in separate processes.**
- **Settings go in `config.py` or at the top of an entry point,** never command-line arguments.
- **Secrets:** `.env` holds the API keys. Never print, copy or commit it. `data/` is not in git.
- **Git:** branch `main`; commit messages carry no AI attribution lines.
- Always work inside the venv (`venv/`).

## Quick self-check once you are done

You should be able to answer, with file names:
1. When does the clock start for news published at 18:30 on a Friday, and where is that decided?
2. Why do the overnight studies use `p_*` columns and not the plain `CONTENT` columns?
3. How is a gain judged "real", and why are whole days resampled?
4. Where do the embeddings come from, and why is the PCA fitted on training years only?
5. What did the 2026 test show, and which files hold it?
