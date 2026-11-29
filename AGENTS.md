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
1. **Intraday:** the 60-minute move after the clock starts (all news). Result: direction is a coin
   flip; size is predictable, mostly from timing and volatility.
2. **Overnight:** news outside trading hours, move from the last price at publication P to the next
   open, minus SPY over the same window.
3. **News value** (`scripts/news_value.py`): the overnight study with a stronger price baseline
   (daily market features) plus FinBERT embeddings, a large-move target and a nightly long/short
   ranking. Tested on 2020-2023, the 2024-2025 holdout, and a one-time 2026 test.
   Final answer: news reliably helps predict **size** and **large moves**, not **direction**, and
   there is no trading edge after costs in 2026.

Read `README.md` fully before any code. It has every result table.

## 1. Settings and entry point

| File | What to learn |
|---|---|
| `config.py` | Every setting lives here (no command-line arguments, by the owner's rule). Note `STUDY_START/END`, `HOLDOUT_START = 2024-01-01`, `TEST_YEARS = 2020-2023`, `STUDY`, `MODELS`, `FEATURE_SETS`, and the data paths (`NEWS_DIR`, `BARS_DIR`, `EVENTS_PATH`, `FEATURES_PATH`, `FINBERT_PATH`). |
| `main.py` | Runs the stages listed in `config.STAGES` in order. Each stage is one module's `run()`. |

Pipeline order: `test_pull -> download -> events -> finbert -> features -> baselines -> train -> compare -> report -> holdout`.

## 2. Getting the data (`src/sentimove/`)

| File | What to learn |
|---|---|
| `alpaca.py` | `AlpacaClient.news()` / `.bars()`: paging, rate limit, retries, and a parquet cache per request under `data/alpaca/`. Keys come from `.env` and are never printed. |
| `test_pull.py` | The go / no-go check run before the big download (does the free plan return old news and full-market bars?). |
| `universe.py` | Which 100 stocks: the `INCLUDE_TICKERS` first, then by dollar volume, minus `EXCLUDE_TICKERS`. |
| `download.py` | One news file and one bars file per ticker, in `data/news/` and `data/bars/`. |
| `market_calendar.py` | Trading days, open/close and half days, read from SPY's own bars. `clock_start()` holds the key timing rule. `to_ns()` is used everywhere because timestamps come back in mixed units. |

**Timing rule (most important idea in the project):** news during trading hours starts the clock at the
next 5-minute bar; news before the open, after the close or on a weekend starts it at the next open.
No feature may use a price at or after the clock start.

## 3. Events and targets

| File | What to learn |
|---|---|
| `events.py` | Drops round-up articles (lists about many stocks), merges articles on one stock into one event, and adds one **control row** per event (a quiet time with no news) for comparison. `article_ids` = articles at the clock start; `n_followups` came later and is not a feature. |
| `targets.py` | What is predicted: `excess_60`, `direction`, `magnitude`, plus peak, fade, gap. All in percent, minus the market. |

## 4. Features (read slowly)

| File | What to learn |
|---|---|
| `sentiment.py` | VADER and Loughran-McDonald scores, and headline-type flags (earnings, analyst, merger, ...). |
| `finbert.py` | Frozen FinBERT positive/negative/neutral per article, cached by article id. `event_articles()` lists every headline in an event. |
| `features.py` | **The core file.** Three column groups split at publication time P: `CONTEXT` (timing, attention, prices up to P), `CONTENT` (what the news says), `REACTION` (P to clock start). `CONTENT_AT_P` (`p_*` columns) uses only articles already published at P; the overnight studies must use it, never `CONTENT`. `overnight_target` lines up the stock's and SPY's windows. |
| `market_features.py` | Daily features added by the news-value study (`MARKET` list): momentum, RSI, moving averages, ATR, 52-week high, usual gap, earnings timing (from earnings headlines), the stock's usual news move. Everything uses only sessions closed by P. |

## 5. Splits, models, training, scoring

| File | What to learn |
|---|---|
| `splits.py` | `walk_forward`: train on everything before a test year minus one day, test that year. `holdout_split`: train before `HOLDOUT_START`, test from it. `development_rows` keeps the holdout out. |
| `models/base.py` | The shared shape of a model file: `NAME`, `FAMILY`, `GRID`, `make(task, params, seed)`; `predict()`; scaling and log-scale helpers. |
| `models/ridge.py`, `elastic_net.py`, `lightgbm_model.py`, `random_forest.py` | Linear and tree models. |
| `models/torch_base.py`, `mlp.py`, `gru.py` | Neural models and their shared training loop (early stopping, 3 seeds). |
| `models/__init__.py` | `load(name)` imports lazily. **PyTorch and LightGBM crash in one process on this Mac**: they are always kept in separate processes. |
| `train.py` | `STUDIES` (intraday / overnight), `load_rows()`, `fit_best()` (tune on the most recent 15% of training dates, refit on all), `split_plan()`, and the walk-forward loop. |
| `baselines.py` | The naive forecasts every model must beat. |
| `evaluate.py` | AUROC, accuracy, log loss, MAE, skill. |
| `compare.py` | Is a gain real? Day-block bootstrap (whole days resampled together) plus Holm correction. |
| `holdout.py` | One-time final test of the main pipeline. Refuses to run twice (`DONE` marker). |
| `report.py`, `report_overnight.py` | Tables and charts into `outputs/report/`. |
| `explore.py` | Helpers for the owner's notebook. |
| `final_2026.py` | Points config at `data/final_2026/` (a full rebuilt copy of the study including 2026) and combines old and 2026 files. |

## 6. Scripts (`scripts/`), the experiments

Read in this order.

| File | What it does |
|---|---|
| `embed_headlines.py` | Embeddings of every event headline. `MODEL` picks the model (FinBERT, mean over words). Saved in chunks, resumable. |
| `news_value.py` | **The main final experiment.** `MODE` = `dev` / `holdout` / `final_2026`; feature sets price (old) / price / +content / +emb / +content+emb; targets direction, size, large; ridge and LightGBM; bootstrap comparisons; nightly ranking. |
| `download_2026.py`, `build_2026.py` | Fetch Jan-Nov 2026 data, then rebuild events, FinBERT scores, features and embeddings in `data/final_2026/`. |

## 7. Tests (`tests/`)

Read them to see the rules the code must keep: `test_events_targets.py` (clock-start rules, merging,
controls), `test_features_splits.py` (no feature uses data from the clock start on; splits never
overlap), `test_models.py` (every model fits and predicts, bootstrap and Holm), `test_alpaca.py`
(client against a fake server), `test_universe_download.py`.
Run with `source venv/bin/activate && pytest` (fast, no network).

## 8. Results to look at (`outputs/`, CSVs are in git)

- `outputs/models/`, `outputs/holdout/`: intraday study.
- `outputs/overnight/`, `outputs/holdout_overnight/`: overnight study.
- `outputs/news_value/` (2020-2023), `news_value_holdout/` (2024-2025), `news_value_2026/` (2026):
  `metrics.csv`, `comparisons.csv` (`gain_pct`, `p_holm`, `real`), `ranking.csv`.
- Side experiments (LLM scores, He 2023 replication, Qwen3, fine-tuned FinBERT) were removed from the
  code; README "What did not help" has their results, and git commit `2c88e11` has their code.

## Rules you must keep

- **Never rerun a one-time test.** The 2024-2025 holdout has already been used (twice for news value)
  and 2026 has been run once (`outputs/*/DONE` markers). Do not tune anything against them.
- **Never look past P.** Any new feature for the overnight studies may use only articles published
  and bars closed by publication time P.
- **Keep PyTorch and LightGBM in separate processes.**
- **Settings go at the top of files or in `config.py`,** never command-line arguments.
- **Secrets:** `.env` holds the API keys. Never print, copy or commit it. `data/` is not
  in git.
- **Git:** branch `main`; commit messages carry no AI attribution lines.
- Always work inside the venv (`venv/`).

## Quick self-check once you are done

You should be able to answer, with file names:
1. When does the clock start for news published at 18:30 on a Friday, and where is that decided?
2. Why does the overnight study use `p_*` columns and not the plain `CONTENT` columns?
3. How is a gain judged "real", and why are whole days resampled?
4. Where do the embeddings come from, and why is the PCA fitted on training years only?
5. What did the 2026 test show, and which file holds it?
