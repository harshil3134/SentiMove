# SentiMove

**Does what the news says help predict how a stock moves next, beyond what prices alone tell us? And when
exactly does the price react?**

- **Overnight, news has a large effect:** reading every relevant article published since the close, news
  accounts for much of the move to the next open (direction AUROC 0.53 → 0.63 in 2020–2023, 0.60 in
  2024–2025; size and large-move predictions 5.6–8.4% better).
- **But it is priced in fast:** by 9:00 am pre-market trading has absorbed most of it, and during trading
  hours 80–84% of the price reaction comes **before** the Benzinga article is published.
- **So** news helps explain moves and predict how big they will be, but not give a direction forecast that
  can be traded after costs.

Data: Benzinga news with exact publication times and 5-minute prices from Alpaca, for the 100 most heavily
traded US stocks plus SPY, January 2016 to November 2026.

**See the results:** the report has two parts. [`outputs/report/report.md`](outputs/report/report.md) holds
the prediction studies, with key findings, conclusion and limits.
[`outputs/report/timing.md`](outputs/report/timing.md) holds the timing analysis. The notebook
[`notebooks/results.ipynb`](notebooks/results.ipynb) reads only saved results (no data or training needed).

## Part A: prediction studies

Four studies. Each test period is predicted by models trained only on earlier years. A gain counts as **real**
only if it survives a day-block bootstrap with Holm correction.

| Study | Question | Main result |
|---|---|---|
| **1. Intraday** | the 60 minutes after news (all news) | Direction is a coin flip (AUROC 0.51). Size is predictable: **5.9%** less error than a simple baseline in 2020–2023 and **4.4%** in the 2024–2025 holdout, mostly from timing and volatility. The headline itself adds only 0.3–0.6%. |
| **2. Overnight** | news outside trading hours, publication → next open | The news content cuts the size error by **3.6%** in 2020–2023 and **4.1%** in the holdout. Its help on direction (AUROC 0.551 → 0.577) mostly disappears in the holdout (0.552 → 0.559). |
| **3. News value** | study 2 against a strong price model, with FinBERT embeddings | The news improves size and large-move predictions in all three periods (table below). The direction edge fades to nothing by 2026. |
| **4. Every relevant article** (main) | studies 2–3 read only the first headline; study 4 reads all of them | News explains the overnight move far better (direction AUROC 0.63), but little is left by 9:00 am (section below). |

**Study 3: error removed by adding the news to the price model** (✓ = real):

| | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| Size of move, ridge | 2.0% ✓ | 3.9% ✓ | 2.6% ✓ |
| Size of move, LightGBM | 1.6% ✓ | 1.3% ✓ | 1.7% ✓ |
| Large move, ridge | 3.0% ✓ | 4.5% ✓ | 2.3% ✓ |
| Large move, LightGBM | 0.8% | 0.6% | 1.1% ✓ |
| Direction, LightGBM | 0.8% ✓ | 0.2% | −0.5% (worse) |
| Direction AUROC, LightGBM, price → price + news | 0.554 → 0.580 | 0.556 → 0.565 | 0.536 → 0.527 |
| Nightly long/short after costs, % per night, price → price + news | 0.01 → 0.29 | 0.04 → 0.18 | 0.04 → 0.01 |

![Study 3: gain per test period](outputs/report/fig11_news_value_gain_by_period.png)

### AUROC by study and model

AUROC measures how well a model ranks events: 0.50 = guessing, 1.00 = perfect. It is used instead of
accuracy because accuracy hides the story here (about 50% for direction looks like failure; about 90% for
large moves looks like success, but saying "not large" every time already scores 90%).

**Direction (up vs down)**

| Model | Study 1 intraday, 2020–23 | Study 1, 2024–25 | Study 2 overnight, 2020–23 (no news → news) | Study 2, 2024–25 (no news → news) |
|---|---|---|---|---|
| Ridge | 0.505 | 0.512 | 0.525 → 0.558 | 0.516 → 0.531 |
| Elastic net | 0.505 | 0.512 | 0.525 → 0.562 | 0.516 → 0.532 |
| LightGBM | 0.511 | 0.514 | 0.550 → 0.577 | 0.552 → 0.559 |
| Random forest | 0.510 | 0.512 | 0.552 → 0.577 | 0.551 → 0.552 |
| MLP | 0.507 | 0.513 | 0.543 → 0.563 | 0.549 → 0.547 |
| GRU | 0.508 | 0.515 | 0.556 → 0.575 | 0.554 → 0.554 |

Study 1 uses all features (context, content and first reaction).

**Study 3 (price model → price + news), direction and large move**

| Model | Target | 2020–23 | 2024–25 | 2026 |
|---|---|---|---|---|
| Ridge | direction | 0.533 → 0.561 | 0.521 → 0.532 | 0.517 → 0.507 |
| LightGBM | direction | 0.554 → 0.580 | 0.556 → 0.565 | 0.536 → 0.527 |
| Ridge | large move | 0.786 → 0.799 | 0.796 → 0.812 | 0.743 → 0.749 |
| LightGBM | large move | 0.833 → 0.833 | 0.841 → 0.844 | 0.773 → 0.777 |

Direction stays close to guessing (at best 0.58, and about 0.53 in 2026). Large moves are predicted well
(about 0.75–0.84), and the news adds a small, real gain there.

- **What holds up:** the news reliably helps predict how big the overnight move will be, and whether a large
  move is coming. The embeddings carry most of that gain. The daily market features help even more (4–12%).
- **What does not:** direction, where the gain shrinks every period and turns slightly negative in 2026. The
  nightly long/short earns almost nothing after costs in 2026, and after-hours spreads are wider than the cost
  assumed here.
- **What did not help** (code removed; kept in git history at commit `2c88e11`):
  - LLM headline scores (gpt-oss-20b): no gain.
  - The He (2023) word-count method: AUROC 0.47–0.52 with honest timing.
  - A 5× bigger embedding model (Qwen3): the same as FinBERT.
  - Fine-tuned FinBERT: 0.5–1.9% worse than frozen embeddings.
- **Limits:**
  - 100 heavily traded US stocks only.
  - Earnings dates are taken from the news itself.
  - The 2024–2025 holdout was used twice, the 2026 test once.

## Study 4: every relevant article (the all-news design)

A hand check of the data found two problems in studies 2 and 3:

1. **They read only the first headline.** An overnight event was anchored on its first article after the
   close, and the model read only that one (in 99.5% of events), while the target (the move to the open)
   also held the reaction to every later headline.
   - Large moves had a median of 3 articles, and the model saw 1 of them in 100% of cases.
   - Nvidia's affair, ouster and reinstatement headlines all came after the article the model read.
2. **Many headlines were not about the stock.** About 28% of the headlines read did not name the company
   (a TotalEnergies deal tagged CVX, a Valentine's games list tagged MSFT), and about 5% were automatic filler.

Study 4 (`run_all_news.py`, `src/sentimove/studies/all_news.py`) fixes both:

- **Relevance filter** (`features/relevance.py`): keeps articles that name the company or tag only that
  stock, and drops filler, round-ups and other companies' news. Checked by reading random kept and
  dropped headlines. Every kept article gets FinBERT scores and an embedding.
- **Every article is read:** counts, relevance-weighted average tone, the most negative and most positive
  headline, headline types, and the average embedding.
- **Three designs:**

| Design | One row per | Reads | Target |
|---|---|---|---|
| **Explain** | stock and morning | all relevant news since the close (to 9:00) | close → open: how much of the overnight move the news *accounts for* (not a forecast) |
| **Forecast** | stock and morning | the same, plus prices up to 9:00 | 9:00 → open: an honest, tradeable forecast |
| **Intraday** | 5-minute burst of news | this burst plus all news since the close | the next 60 minutes |

- **Three versions of every target:** minus SPY, minus beta × SPY (the standard event-study adjustment),
  and the raw move.
- **Testing:** the same walk-forward 2020–2023, then 2024–2025 and 2026 once each. These periods had
  already been seen by studies 1–3, so they are reruns, not fresh tests.

**Error removed by adding the news to the price model** (LightGBM, minus SPY, ✓ = real):

| Design | Target | 2020–23 | 2024–25 | 2026 |
|---|---|---|---|---|
| Explain | direction | +4.6% ✓ | +2.8% ✓ | −0.7% |
| Explain | large move | +7.1% ✓ | +8.4% ✓ | +2.4% |
| Explain | size | +5.6% ✓ | +7.8% ✓ | +2.7% ✓ |
| Explain, minus beta × SPY | large move | +8.3% ✓ | +10.0% ✓ | +5.0% ✓ |
| Forecast | direction | +0.5% ✓ | +0.1% | −0.2% |
| Forecast (ridge) | size | +0.4% ✓ | +1.4% ✓ | +1.2% ✓ |
| Intraday | size | +0.6% ✓ | +0.7% ✓ | +0.1% |

**Direction AUROC, price model → price + all news** (LightGBM):

| Design | 2020–23 | 2024–25 | 2026 |
|---|---|---|---|
| Explain | 0.527 → **0.629** | 0.537 → **0.603** | 0.534 → 0.547 |
| Explain, without "shares slide…" articles | 0.528 → **0.626** | 0.540 → **0.597** | 0.535 → 0.546 |
| Forecast | 0.575 → 0.588 | 0.576 → 0.580 | 0.538 → 0.537 |
| Intraday | 0.503 → 0.507 | 0.497 → 0.502 | 0.502 → 0.507 |

- **News moves stocks a lot overnight, and reading all of it shows that.** With every relevant article,
  the news accounts for a far larger part of the close → open move than in study 3 (direction AUROC
  0.63, against 0.58). The gain survives removing articles that report the move itself, and minus
  beta × SPY gives the largest gains, so subtracting the market does not hide it.
- **By 9:00 am the price has already absorbed most of it.** About half the overnight move happens before
  9:00, so the forecast design gains little, and the nightly long/short earns about 0% after costs
  in 2024–2026.
- **During trading hours, news does not predict the next hour's direction,** even with the whole day's
  articles; it helps a little with size. Part B explains why.
- **2026 is weaker because the news feed changed.** 39% of 2026 articles are stamped at exactly :01 or
  :31 past the hour (6% in 2025), and the number of stock-mornings with news nearly doubled while
  earnings articles per morning fell. The model trained on 2016–2025 faces thinner, machine-made news.
- The explain design's nightly long/short (about 1.4% a night) is **not** a trading result: it uses news
  published during the move it measures.

Results: `outputs/all_news_dev/`, `outputs/all_news_holdout/`, `outputs/all_news_final_2026/`; report section 11 and figure 14.

## Hyperparameter tuning check (study 4, overnight)

Were the results held back by the small fixed grids? `run_tuning.py` (`src/sentimove/studies/tuning.py`)
re-runs the explain and forecast designs on 2020–2023 only, with an Optuna search inside each training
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

- **One row = one news event** (stock, time). Articles on one stock within 30 minutes are merged. Round-up
  articles (lists about many stocks) are dropped. One quiet "control" time per event is added for comparison.
- **When the clock starts:**
  - News during trading hours starts the clock at the next 5-minute bar.
  - News before the open, after the close or on a weekend starts it at the next open.
  - No feature uses a price from after the news. For the overnight studies, only articles already published
    at the prediction time are used.
- **Every move is measured against the market:** stock return minus SPY over the same window.
- **Features:**
  - price context (timing, recent returns, volatility, volume, the market)
  - news content (VADER, Loughran-McDonald, FinBERT, headline type)
  - the first reaction (study 1 only)
  - daily market features and FinBERT embeddings (study 3)
- **Models:**
  - Studies 1–2: ridge, elastic net, LightGBM, random forest, MLP and a GRU on the last 12 bars.
  - Study 3: ridge and LightGBM.
- **Testing:**
  - walk-forward 2020–2023
  - a one-time 2024–2025 holdout
  - a one-time 2026 test on data downloaded after the design was frozen
  - naive baselines, and day-block bootstrap with Holm correction

## Code layout

```
config.py             all shared settings, in eight labelled sections (no command-line arguments)
build_data.py         1. download the data and build events, features and embeddings
run_intraday.py       2. study 1: train, compare, report
run_overnight.py      3. study 2: train, compare, report
run_news_value.py     4. study 3: MODE = dev / holdout / final_2026
run_all_news.py       5. study 4, all-news design: MODE = dev / holdout / final_2026
build_2026.py         data for the one-time 2026 test
run_timing.py         Part B: SEC filings, 1-minute bars, timing analyses, timing.md
run_tuning.py         tuning check: Optuna search + LightGBM input changes, study 4, 2020-2023

src/sentimove/
  data/         Alpaca client, stock list, downloads, trading calendar, the 2026 copy,
                SEC EDGAR filings (edgar.py), 1-minute bars (minute_bars.py)
  events/       articles -> news events (+ control times); targets (what happened next)
  features/     price context, news content, FinBERT, daily market features, embeddings,
                relevance filter and the relevant-article table (study 4)
  models/       ridge, elastic net, LightGBM, random forest, MLP, GRU (one file each)
  evaluation/   walk-forward splits, baselines, scores, "is the gain real?" (bootstrap + Holm)
  studies/      studies 1-2 (train.py, holdout.py), study 3 (news_value.py), study 4 (all_news.py),
                Part B (timing.py)
  report/       tables and charts -> outputs/report/report.md (Part A) and timing.md (Part B)
tests/          timing rules, no look-ahead, splits, models, report helpers
notebooks/      results.ipynb: every result, from the saved CSVs
outputs/        saved results (CSVs and charts; large forecast files are not in git)
```

A file-by-file reading guide is in [`AGENTS.md`](AGENTS.md).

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
| Study 1 | `python run_intraday.py` | about 1 h for all six models |
| Study 2 | `python run_overnight.py` | about 30 min |
| Study 3, 2020–2023 | `python run_news_value.py` | about 40 min |
| 2026 data | `python build_2026.py` | about 1 h |
| Study 4 | `python run_all_news.py` (set `STEPS` to the full list the first time) | about 2–3 h for all three test periods |
| Part B | `python run_timing.py` (needs `SEC_CONTACT_EMAIL` in `.env`) | 1-minute bars about 1 h (3 GB); analyses a few minutes |
| Tuning check | `python run_tuning.py` (after study 4) | about 3 h (resumable per design and model) |

The 2024–2025 holdout and the 2026 test refuse to run a second time (a `DONE` marker in their output folder),
so their saved results are final. PyTorch and LightGBM cannot share one process on a Mac, so the code keeps
them apart.

## Credits

The evaluation approach (block bootstrap, Holm correction, leakage tests) follows the NewsGate course project
by Vyom Shah, Harshil Patel and Harmit Patel. Not investment advice.
