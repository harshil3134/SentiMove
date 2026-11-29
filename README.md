# SentiMove

**Does what the news says help predict how a stock moves next, beyond what prices alone tell us?**

A little, and reliably, for **how big** the move will be and **whether a large move is coming**: 2–5% better in
every test period, including a one-time test on 2026 data that nobody looked at while designing the study.
Not for **up vs down**, and not enough to trade on after costs.

Data: Benzinga news with exact publication times and 5-minute prices from Alpaca, for the 100 most heavily
traded US stocks plus SPY, January 2016 to November 2026.

**See the results:** open [`notebooks/results.ipynb`](notebooks/results.ipynb). It reads only the saved
results, so it needs no data and no training. The full report with charts is in
[`outputs/report/report.md`](outputs/report/report.md).

## Results

Three studies. Each test period is predicted by models trained only on earlier years. A gain counts as **real**
only if it survives a day-block bootstrap with Holm correction.

| Study | Question | Main result |
|---|---|---|
| **1. Intraday** | the 60 minutes after news (all news) | Direction is a coin flip (AUROC 0.51). Size is predictable: **5.9%** less error than a simple baseline in 2020–2023 and **4.4%** in the 2024–2025 holdout, mostly from timing and volatility. The headline itself adds only 0.3–0.6%. |
| **2. Overnight** | news outside trading hours, publication → next open | The news content cuts the size error by **3.6%** in 2020–2023 and **4.1%** in the holdout. Its help on direction (AUROC 0.551 → 0.577) mostly disappears in the holdout (0.552 → 0.559). |
| **3. News value** (main) | study 2 against a strong price model, with FinBERT embeddings | The news improves size and large-move predictions in all three periods (table below). The direction edge fades to nothing by 2026. |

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
run_news_value.py     4. study 3 (main): MODE = dev / holdout / final_2026
build_2026.py         data for the one-time 2026 test

src/sentimove/
  data/         Alpaca client, stock list, downloads, trading calendar, the 2026 copy
  events/       articles -> news events (+ control times); targets (what happened next)
  features/     price context, news content, FinBERT, daily market features, embeddings
  models/       ridge, elastic net, LightGBM, random forest, MLP, GRU (one file each)
  evaluation/   walk-forward splits, baselines, scores, "is the gain real?" (bootstrap + Holm)
  studies/      studies 1-2 (train.py, holdout.py) and study 3 (news_value.py)
  report/       tables and charts -> outputs/report/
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

The 2024–2025 holdout and the 2026 test refuse to run a second time (a `DONE` marker in their output folder),
so their saved results are final. PyTorch and LightGBM cannot share one process on a Mac, so the code keeps
them apart.

## Credits

The evaluation approach (block bootstrap, Holm correction, leakage tests) follows the NewsGate course project
by Vyom Shah, Harshil Patel and Harmit Patel. Not investment advice.
