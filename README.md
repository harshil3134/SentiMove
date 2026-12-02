# SentiMove

**Does what the news says help predict how a stock moves next, beyond what prices alone tell us? And when
exactly does the price react?**

- **Overnight, news has a large effect:** reading every relevant article published since the close, news
  accounts for much of the move to the next open (direction AUROC 0.53 → 0.63 in 2020–2023, 0.60 in
  2024–2025; LightGBM's size and large-move predictions 5.6–8.4% better).
- **But it is priced in fast:** by 9:00 am pre-market trading has absorbed most of it, and during trading
  hours 80–84% of the price reaction comes **before** the Benzinga article is published.
- **So** news helps explain moves and predict how big they will be, but not give a direction forecast that
  can be traded after costs.

Data: Benzinga news with exact publication times and 5-minute prices from Alpaca, for the 100 most heavily
traded US stocks plus SPY, January 2016 to November 2026.

**See the results:** the report has two parts. [`outputs/report/report.md`](outputs/report/report.md) holds
the three prediction studies, with data and preprocessing, key findings, conclusion and limits.
[`outputs/report/timing.md`](outputs/report/timing.md) holds the timing analysis, and
[`outputs/report/earlier_design.md`](outputs/report/earlier_design.md) the first, one-headline version of
the studies. The notebook
[`notebooks/results.ipynb`](notebooks/results.ipynb) reads only saved results (no data or training needed).

## Part A: prediction studies

Three studies. **Every one reads every relevant article known at the moment of prediction**: articles about
the company (relevance filter), each scored for sentiment (VADER, Loughran–McDonald, FinBERT) and turned
into a FinBERT embedding, then combined (counts, weighted average tones, extremes, headline types, the
average embedding). Five models, each trained with prices only and with prices plus the news. Each test
period is predicted by models trained only on earlier years; a gain counts as **real** only if it survives
a day-block bootstrap with Holm correction. Code: `run_studies.py`, `src/sentimove/studies/main.py`
(tables built by `run_all_news.py`).

| Study | One row per | Reads | Target |
|---|---|---|---|
| **1. Intraday** | 5-minute burst of news during trading | this burst + every relevant article earlier that day | the next 60 minutes |
| **2. Overnight forecast** | stock and trading morning | every relevant article since the close, prices up to 9:00 | 9:00 → open: an honest forecast |
| **3. Overnight explain** | stock and trading morning | the same news, prices up to the close | close → open: how much of the overnight move the news *accounts for* (not a forecast) |

All targets are the stock's move minus SPY's; study 3 is also checked minus beta × SPY, on the raw move,
and without headlines that report the move itself ("shares slide").

![What reading every article adds, by study](outputs/report/fig_studies_overview.png)

### Direction AUROC, prices only → prices + all news

AUROC measures how well a model ranks events: 0.50 = guessing, 1.00 = perfect. It is used instead of
accuracy because accuracy hides the story here (about 50% for direction looks like failure; about 90% for
large moves looks like success, but saying "not large" every time already scores 90%).

**Study 1, intraday**

| Model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.500 → 0.499 | 0.498 → 0.505 | 0.492 → 0.497 |
| elastic net | 0.500 → 0.498 | 0.498 → 0.505 | 0.492 → 0.497 |
| LightGBM | 0.503 → 0.507 | 0.497 → 0.502 | 0.502 → 0.507 |
| random forest | 0.505 → 0.500 | 0.495 → 0.502 | 0.498 → 0.500 |
| MLP | 0.504 → 0.502 | 0.502 → 0.512 | 0.489 → 0.500 |

**Study 2, overnight forecast (9:00 → open)**

| Model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.543 → 0.551 | 0.546 → 0.544 | 0.533 → 0.535 |
| elastic net | 0.542 → 0.543 | 0.546 → 0.544 | 0.534 → 0.535 |
| LightGBM | 0.575 → 0.588 | 0.576 → 0.580 | 0.538 → 0.537 |
| random forest | 0.574 → 0.579 | 0.580 → 0.577 | 0.536 → 0.530 |
| MLP | 0.574 → 0.565 | 0.575 → 0.567 | 0.544 → 0.544 |

**Study 3, overnight explain (close → open)**

| Model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.534 → 0.622 | 0.538 → 0.600 | 0.537 → 0.543 |
| elastic net | 0.535 → 0.622 | 0.538 → 0.601 | 0.538 → 0.542 |
| LightGBM | 0.527 → 0.629 | 0.537 → 0.603 | 0.534 → 0.547 |
| random forest | 0.530 → 0.627 | 0.538 → 0.603 | 0.528 → 0.540 |
| MLP | 0.533 → 0.631 | 0.544 → 0.610 | 0.543 → 0.552 |

### Error removed by adding the news to the price model (LightGBM, ✓ = real)

| Study | Task | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| Study 1: intraday | direction | +0.1% | +0.1% | +0.0% |
| Study 1: intraday | large move | +0.6% ✓ | +1.1% ✓ | -0.4% |
| Study 1: intraday | size | +0.6% ✓ | +0.7% ✓ | +0.1% |
| Study 2: forecast 9:00 → open | direction | +0.5% ✓ | +0.1% | -0.2% |
| Study 2: forecast 9:00 → open | large move | -0.1% | +0.1% | +0.7% |
| Study 2: forecast 9:00 → open | size | +0.1% | +0.7% ✓ | +0.4% |
| Study 3: explain close → open | direction | +4.6% ✓ | +2.8% ✓ | -0.7% |
| Study 3: explain close → open | large move | +7.1% ✓ | +8.4% ✓ | +2.4% |
| Study 3: explain close → open | size | +5.6% ✓ | +7.8% ✓ | +2.7% ✓ |

- **Overnight, news explains a large part of the move** (study 3): every model rises from about 0.53 to
  0.62–0.63 in 2020–2023 and to 0.60–0.61 in 2024–2025; across the five models, large-move forecasts
  improve by 4–10% and size forecasts by 4–8%.
- **By 9:00 am most of it is priced in** (study 2): the forecast gains about 0.01 AUROC at most.
- **During trading hours news does not predict direction** (study 1): AUROC about 0.50 for every model;
  Part B shows why.
- **2026 is weaker everywhere**: Benzinga's feed changed (39% of 2026 articles stamped at exactly :01 or
  :31 past the hour, against 6% in 2025).
- **Full results:** [`outputs/report/report.md`](outputs/report/report.md) (with the data and preprocessing
  details, every model, task and period, results by year and with or without earnings news).

### The earlier design: one headline per event

The first version of the studies anchored each event on its first article. Overnight it predicted at the
publication time of the first headline after the close, so it could read only that headline (99.5% of
events), often not about the company (about 28% of headlines did not name it), while the target held the
reaction to every later headline. Intraday it read only the articles in the same 5-minute burst, with no
relevance filter and no embeddings. A hand check of the data found this; reading every relevant article
raised the overnight direction AUROC from 0.58 to 0.63. The earlier results are kept for comparison in
[`outputs/report/earlier_design.md`](outputs/report/earlier_design.md) (code: `run_intraday.py`,
`run_overnight.py`, `run_news_value.py`).

**What did not help** (code removed; kept in git history at commit `2c88e11`): LLM headline scores
(gpt-oss-20b), the He (2023) word-count method, a 5× bigger embedding model (Qwen3, the same as FinBERT),
and fine-tuned FinBERT (0.5–1.9% worse than frozen embeddings).

## Hyperparameter tuning check (studies 2 and 3)

Were the results held back by the small fixed grids? `run_tuning.py` (`src/sentimove/studies/tuning.py`)
re-runs studies 2 and 3 (forecast and explain) on 2020–2023 only, with an Optuna search inside each training
period (last two training years as validation) for ridge, elastic net, LightGBM, random forest and MLP,
plus six changes to LightGBM's inputs. Holdout and 2026 untouched. Write-up:
[`outputs/tuning/tuning.md`](outputs/tuning/tuning.md).

![Current vs tuned AUROC](outputs/tuning/fig17_tuning.png)

- Tuning moves up/down AUROC by at most ±0.005 for most models; LightGBM +0.002 on both designs.
- Biggest gains where the old grid was weakest: random forest (large moves +2–2.6% log loss), elastic net
  on the forecast design (0.543 → 0.558).
- No LightGBM input change beats tuned LightGBM; ranking inputs within the morning and volatility-scaled
  size targets hurt large-move and size forecasts by 2–7%.
- The news gain survives tuning: explain-design AUROC about 0.53 → 0.63 for every model.

## Part B: timing analysis (when do prices react?)

Kept separate from the prediction studies because it looks at prices on both sides of each article, so
it explains rather than predicts (`run_timing.py`, `src/sentimove/studies/timing.py`, report
[`timing.md`](outputs/report/timing.md)). Data: 1-minute bars for the 100 stocks and SPY (2016–2026) and
15,942 SEC 8-K/6-K filings with acceptance times to the second.

![Price path around a Benzinga article](outputs/report/fig16_minute_reaction.png)

- **The price reacts before the article.** On average 80% (positive headlines) and 84% (negative) of the
  move from 30 minutes before to 30 minutes after a trading-hours article happens before publication.
  Headline tone matches the move 1–5 minutes before publication (AUROC 0.534, strongly worded headlines)
  and hardly at all after (0.507).
- **Benzinga's delay is irregular.** Against SEC filings of the same event, Benzinga is usually first on
  earnings (it publishes the press release before the 8-K), but on executive changes, deals and guidance
  it is often minutes late and 25–36% of the time over an hour late. For big moves, the biggest 1-minute
  jump comes before the article 60% of the time (35% after), typically 5–22 minutes before.
- **Around an article** (30 minutes before to 30 after), news helps measure how big the move is (large
  moves +3–4%, size +1.5–2% in 2020–2025) but not its direction (AUROC 0.51–0.53).
- **What is usable at publication:** when a headline confirms the move of the previous 30 minutes, the move
  continues slightly (+0.06% in the next 30 minutes); when it contradicts it, it reverses slightly. Far
  smaller than trading costs.
- SEC filings are too few (about 15 per stock per year, 1–2 during trading hours) to model directly; they
  serve as exact timestamps for checking Benzinga.

Results: `outputs/timing/`; figures 15–16.

## How it works

See the diagram in [`docs/pipeline.md`](docs/pipeline.md).

- **One row = one prediction**, built from every relevant article known at that moment:
  - Study 1 (intraday): each burst of news on a stock during trading hours, plus that day's earlier news.
  - Studies 2–3 (overnight): every article on a stock since the previous close.
  - An article is relevant if it names the company or tags only this stock, and is not a round-up or filler.
  - Articles are combined by counts, weighted means, minimum and maximum, and a mean FinBERT embedding
    (768 numbers squeezed to 32 by a PCA fitted on training years only).
- **When the clock starts:**
  - News during trading hours starts the clock at the next 5-minute bar.
  - News before the open, after the close or on a weekend starts it at the next open.
  - No feature uses a price or an article from after the prediction time.
- **Every move is measured against the market:** stock return minus SPY over the same window (two other
  versions, minus beta × SPY and the raw move, are checked in study 3).
- **Features:**
  - price context (timing, recent returns, volatility, volume, the market, daily market features)
  - news scores (counts, VADER, Loughran-McDonald, FinBERT tone, headline type)
  - FinBERT embeddings of all the articles
- **Models:** ridge, elastic net, LightGBM, random forest and an MLP, each on three feature sets (price;
  price + news scores; price + news scores + embeddings) and three tasks (direction, large move, size).
- **Testing:**
  - walk-forward 2020–2023
  - a one-time 2024–2025 holdout
  - a one-time 2026 test on data downloaded after the design was frozen
  - naive baselines, and day-block bootstrap with Holm correction

## Code layout

```
config.py             all shared settings, in eight labelled sections (no command-line arguments)
build_data.py         1. download the data and build events, features and embeddings
run_intraday.py       2. earlier study 1 (first headline): train, compare, report
run_overnight.py      3. earlier study 2 (first headline): train, compare, report
run_news_value.py     4. earlier study 3 (first headline): MODE = dev / holdout / final_2026
run_all_news.py       5. the relevant-article tables (STEPS) and the earlier study 4
run_studies.py        6. the three main studies, all articles: MODES = dev / holdout / final_2026
build_2026.py         data for the one-time 2026 test
run_timing.py         Part B: SEC filings, 1-minute bars, timing analyses, timing.md
run_tuning.py         tuning check: Optuna search + LightGBM input changes, studies 2-3, 2020-2023

src/sentimove/
  data/         Alpaca client, stock list, downloads, trading calendar, the 2026 copy,
                SEC EDGAR filings (edgar.py), 1-minute bars (minute_bars.py)
  events/       articles -> news events (+ control times); targets (what happened next)
  features/     price context, news content, FinBERT, daily market features, embeddings,
                relevance filter and the relevant-article table (studies 1-3)
  models/       ridge, elastic net, LightGBM, random forest, MLP, GRU (one file each)
  evaluation/   walk-forward splits, baselines, scores, "is the gain real?" (bootstrap + Holm)
  studies/      the three main studies (main.py, on the tables built by all_news.py); earlier design
                (train.py, holdout.py, news_value.py); tuning (tuning.py); Part B (timing.py)
  report/       main.py -> outputs/report/report.md (Part A); build.py -> earlier_design.md;
                timing.py -> timing.md (Part B); tuning.py -> outputs/tuning/tuning.md
tests/          timing rules, no look-ahead, splits, models, report helpers
notebooks/      results.ipynb: every result, from the saved CSVs
outputs/        saved results (CSVs and charts; large forecast files are not in git)
```

A file-by-file reading guide is in [`AGENTS.md`](AGENTS.md).

## Get the data

There are three ways in, from no data at all to a full rebuild:

| You want to | You need | Time |
|---|---|---|
| Read the results | nothing: every table and chart is in `outputs/` (in git), and `notebooks/results.ipynb` reads only those | none |
| Rerun the three studies and the tuning check | the study data bundle, `sentimove_data.zip` (about 2 GB, provided separately) | about 3 h |
| Rebuild everything from the raw sources | a free Alpaca account (API key and secret) | about 6–8 h (see Reproduce) |

**Study data bundle.** `data/` is not in git, so create it in the repository root, then extract
`sentimove_data.zip` into it. The zip holds one folder, `final_2026`, so the files end up in
`data/final_2026/` (for example `data/final_2026/all_news/overnight.parquet`):

```bash
mkdir -p data
unzip sentimove_data.zip -d data/
```

The bundle holds news and 5-minute bars for the 100 stocks and SPY (2016 to Nov 2026), the relevant-article
table with its scores, and the overnight and intraday study tables with their FinBERT embeddings. Then:

```bash
python run_studies.py       # walk-forward 2020-2023; the holdout and 2026 are skipped (DONE markers)
python run_tuning.py        # optional
```

## Reproduce

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your Alpaca API key and secret into .env
pytest                      # about 10 seconds, no network
```

Then, in order. Each script has its few choices (which steps, which test) at its top.

| Step | Command | Rough time (Apple M-series laptop) |
|---|---|---|
| Download and build the data | `python build_data.py` | download about 2 h (20,308 API calls at the rate limit); FinBERT and embeddings about 40 min |
| 2026 data | `python build_2026.py` | about 1 h |
| Article tables | `python run_all_news.py` (set `STEPS` to the full list the first time) | about 2–3 h (also reruns the earlier study 4) |
| Studies 1–3 | `python run_studies.py` | about 3 h for all three periods (resumable per study and model) |
| Earlier design (optional) | `run_intraday.py`, `run_overnight.py`, `run_news_value.py` | about 2 h in all |
| Part B | `python run_timing.py` (needs `SEC_CONTACT_EMAIL` in `.env`) | 1-minute bars about 1 h (3 GB); analyses a few minutes |
| Tuning check | `python run_tuning.py` (after the article tables) | about 3 h (resumable per design and model) |

The 2024–2025 holdout and the 2026 test refuse to run a second time (a `DONE` marker in their output folder),
so their saved results are final. PyTorch and LightGBM cannot share one process on a Mac, so the code keeps
them apart.

## Credits

The evaluation approach (block bootstrap, Holm correction, leakage tests) follows the NewsGate course project
by Vyom Shah, Harshil Patel and Harmit Patel. Not investment advice.
