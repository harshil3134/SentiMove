# Agent guide: how to understand SentiMove, file by file

You are reading a research codebase. Your job is to understand it before changing anything.
Work through the files in the order below. After each step, write down in one or two sentences
what that file does and what it reads and writes. Do not run long jobs, download data, or rerun any
one-time test while you are learning the code.

## 0. What the project is (read first)

SentiMove asks whether the content of financial news helps predict how a stock moves after the news,
beyond what prices alone say. Data: Alpaca (Benzinga news with exact times, 5-minute price bars),
100 heavily traded US stocks plus SPY, 2016 to Nov 2026.

Two parts. **Part A, four prediction studies** (forecasts from what was known at the time):
**The three main studies** (`run_studies.py`, `studies/main.py`): every one reads every *relevant*
article known at prediction time (counts, weighted mean scores, min/max, mean FinBERT embedding -> PCA 32).
1. **Study 1, intraday:** each news burst during trading hours plus the day's earlier news -> next 60 min.
   No direction signal (AUROC about 0.50).
2. **Study 2, overnight forecast:** news since the close, prices up to 9:00 -> 9:00 to the open. Small gain
   (LightGBM 0.575 -> 0.588): by 9:00 most of the news is priced in.
3. **Study 3, overnight explain:** news since the close, prices up to the close -> close to the open (not a
   forecast). Every model rises from about 0.53 to 0.62-0.63 (0.60-0.61 in the 2024-2025 holdout).
Five models x three feature sets (price; + news scores; + embeddings) x three tasks (direction, large, size).
Outputs: `outputs/studies_<mode>/` (`metrics.csv`, `comparisons.csv` with a `rows` column: all / clean).

**Earlier design** (`run_intraday.py`, `run_overnight.py`, `run_news_value.py`, the earlier study 4 in
`run_all_news.py`): one headline per event (the first after the close). Kept for comparison in
`outputs/report/earlier_design.md`; reading every article raises explain AUROC from 0.58 to 0.63.

**Part B, timing analysis** (`run_timing.py`, explanatory, not prediction): with 1-minute bars and SEC
filing times, 80-84% of the price move around a trading-hours article happens before Benzinga publishes
it, and Benzinga's delay is irregular.

**Tuning check** (`run_tuning.py`, 2020-2023 only): an Optuna search per fold for five models and six
LightGBM input changes on studies 2-3 barely move the results (LightGBM +0.002 AUROC); see `outputs/tuning/tuning.md`.

Read `README.md` and `docs/pipeline.md` first, then `outputs/report/report.md` (Part A: data and preprocessing, the three
studies, key findings, conclusion and limits), `outputs/report/earlier_design.md` and `outputs/report/timing.md` (Part B).

## 1. Entry points and settings (repository root)

| File | What to learn |
|---|---|
| `config.py` | Every shared setting, in eight labelled sections (folders, stocks and dates, Alpaca, events, features, testing, studies 1-2, study 3). No command-line arguments, by the owner's rule. |
| `build_data.py` | Builds all data: `test_pull -> download -> events -> finbert -> features -> embed`. `STEPS` at the top. |
| `run_intraday.py`, `run_overnight.py` | Studies 1 and 2: `train -> compare -> report` (`holdout` already done). `STUDY` and `STEPS` at the top. |
| `run_news_value.py` | Earlier study 3 (first headline). `MODE` = `dev` / `holdout` / `final_2026` at the top. |
| `build_2026.py` | Data for the one-time 2026 test: download, combine, then the same build steps on a copy. |
| `run_all_news.py` | Builds the relevant-article tables (`STEPS`: score, articles, build) and runs the earlier study 4 (`run`, `MODE`). |
| `run_studies.py` | **The three main studies.** `MODES` at the top; one spawn process for the non-neural models, one for the MLP; skips a period with `DONE`. |
| `run_timing.py` | Part B. `STEPS`: edgar, minute_bars, window, analyses, report. Needs `SEC_CONTACT_EMAIL` in `.env`. |
| `run_tuning.py` | Tuning check: `STEPS` search, report; `MODELS`. Search code `studies/tuning.py`, write-up `report/tuning.py`. Development years only. |

## 2. Getting the data (`src/sentimove/data/`)

| File | What to learn |
|---|---|
| `alpaca.py` | `AlpacaClient.news()` / `.bars()`: paging, rate limit, retries, a parquet cache per request. Keys come from `.env` and are never printed. |
| `test_pull.py` | The go / no-go check run before the big download. |
| `universe.py` | Which 100 stocks: `INCLUDE_TICKERS` first, then by dollar volume, minus `EXCLUDE_TICKERS`. |
| `download.py` | One news file and one bars file per ticker, in `data/news/` and `data/bars/`. |
| `calendar.py` | Trading days, open/close and half days, read from SPY's own bars. `clock_start()` holds the key timing rule. `to_ns()` is used everywhere because timestamps come back in mixed units. |
| `final_2026.py` | The 2026 test data: `download()`, `combine()` with 2016-2025, `use_final_paths()` points config at `data/final_2026/`. |
| `edgar.py` | SEC 8-K / 6-K filings with acceptance times (UTC, checked against Apple's 4:30 pm earnings), cached in `data/edgar/`. |
| `minute_bars.py` | Resumable 1-minute bar download into `data/bars_1min/` (Part B only; the studies use 5-minute bars). |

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
| `relevance.py` | Is an article about the stock? Names the company or tags only it; filler, round-ups and reaction pieces flagged. |
| `articles.py` | Study 4's table of every relevant (ticker, article) pair with word scores, FinBERT and weights; scores missing articles. |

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
| `news_value.py` | Earlier study 3. Feature sets context only / price / +content / +emb / +content+emb; targets direction, size, large; `event_embeddings()` (headlines published by P), `squeeze()` (PCA fitted on training years only), `score()`, `ranking()`, `run(mode)`. |
| `main.py` | **The three main studies.** `STUDIES`, `MODELS`, `run_group(mode, models)` (one parquet per study and model in `parts/`, resumable), `gather(mode)` (scores all rows, and clean rows for study 1). |
| `all_news.py` | **Tables for the main studies.** `build()`: overnight 9:00 snapshot (targets A = 9:00 -> open, B = close -> open) and intraday bursts with the day so far; `aggregate()` / `mean_embeddings()` over every relevant article; three target versions (minus SPY, minus beta x SPY, raw); `embed_fold()` (PCA per fold, training rows only); `run_design()`; `run(mode)` (earlier study 4). Also Part B's `build_window()`, `run_window()`, `timing_check()`. |
| `timing.py` | **Part B.** Tone vs move by window with 1-minute bars, the average minute path, Benzinga's delay (SEC filings, price jumps), continuation after an article. |

## 7. Report (`src/sentimove/report/`)

| File | What to learn |
|---|---|
| `main.py` | **Writes `outputs/report/report.md`:** data and preprocessing, the three studies (AUROC, gain, embedding, by-year, earnings and target-version tables), figures `fig_studies_overview.png`, `fig_study{1,2,3}_direction.png`, `fig_articles_per_morning.png`. |
| `build.py` | The earlier design: sections 1-8 and assembly of `outputs/report/earlier_design.md`; style constants. |
| `overnight.py` | Section 9 (study 2, development vs holdout). |
| `news_value.py` | Section 10 (study 3): gain per test period, direction over time, nightly ranking. |
| `all_news.py` | Section 11 (earlier study 4). |
| `tuning.py` | `outputs/tuning/` metrics, comparisons, tuning.md, fig17. |
| `timing.py` | Part B: writes the separate `outputs/report/timing.md` (figures 15-16) and the short Part B summary in `report.md`. |
| `explore.py` | Helpers for the owner's exploration notebooks. |

## 8. Tests and results

- `tests/`: `test_events_targets.py` (clock-start rules, merging, controls), `test_features_splits.py`
  (no look-ahead, splits never overlap), `test_models.py` (models, bootstrap, Holm, report helpers),
  `test_alpaca.py` (client against a fake server), `test_universe_download.py`.
  Run with `source venv/bin/activate && pytest` (about 10 seconds, no network).
- `outputs/` (CSVs in git): `models/`, `holdout/` (study 1); `overnight/`, `holdout_overnight/`
  (study 2); `news_value/`, `news_value_holdout/`, `news_value_2026/` (study 3: `metrics.csv`,
  `comparisons.csv` with `gain_pct`, `p_holm`, `real`; `ranking.csv`); `all_news_dev/`, `_holdout/`,
  `_final_2026/` (earlier study 4); `studies_dev/`, `_holdout/`, `_final_2026/` (the three main
  studies); `tuning/`; `timing/` (Part B); `report/` (charts, report.md, timing.md).
- Side experiments (LLM scores, He 2023 replication, Qwen3, fine-tuned FinBERT) were removed from the
  code; the README has their results and git commit `2c88e11` has their code.

## Rules you must keep

- **Never rerun a one-time test.** The 2024-2025 holdout and 2026 have been used (and rerun once for
  the three main studies) (`outputs/*/DONE`). Do not tune anything against them.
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
