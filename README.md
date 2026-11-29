# SentiMove

How do stocks react to news, measured from the minute the news comes out?

News during trading hours can spike a stock and then fade by the close; news after hours shows up
the next morning. This project uses timed news and intraday prices from Alpaca to test whether what
a headline says helps predict the **direction** and the **size** of the move that follows.

## Design in short

- **One row = one news event** (stock, time). Articles on the same stock within 30 minutes are merged.
- **The clock starts** at the next 5-minute bar for news during trading hours, and at the next open
  for news before the open, after the close, or on a weekend.
- **Targets:** direction and size of the next 60-minute move (minus the market), plus the peak,
  the fade back from the peak, and the overnight gap.
- **Models:** two per family — ridge and elastic net; LightGBM and random forest; an MLP and a GRU.
  Each is trained on "context only" and on "context + news content".
- **Testing:** walk-forward in time, a final holdout touched once, naive baselines, confidence
  ranges from resampling whole days, and a correction for running many comparisons.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your Alpaca API key and secret into .env
```

## Run

All settings are variables at the top of `config.py`. There are no command-line arguments.

```bash
python main.py
pytest
```

The first stage, `test_pull`, checks what the Alpaca account really returns (old news, old bars,
which price feed) before anything large is downloaded.

## Status

- [x] Alpaca client (paged, rate-limited, cached) and the test pull
- [x] Full download: 100 stocks plus SPY, 2016–2025, news with exact times and 5-minute bars
- [x] Events and targets: clock-start rules, round-up filter, merging, control rows
- [x] Features (context vs news content) and naive baselines, walk-forward 2020–2023
- [x] FinBERT scores for headlines and summaries
- [x] Features split at publication time: before the news / news content / reaction so far
- [x] Linear and tree models (ridge, elastic net, LightGBM, random forest) with significance tests
- [x] Neural models (MLP, GRU on the last 12 bars)
- [x] Report: tables and charts in `outputs/report/`
- [x] One-time holdout run (2024–2025)
- [x] News-value test: daily market features, FinBERT embeddings, nightly ranking (`scripts/news_value.py`)
- [x] Side experiments (LLM scores, He (2023) replication, Qwen3 embeddings, fine-tuned FinBERT): tried, removed from the code
- [x] 2026 download and one-time final test on Jan–Nov 2026

## Credits

The evaluation approach (block bootstrap, Holm correction, leakage tests) follows the NewsGate
course project by Vyom Shah, Harshil Patel and Harmit Patel. Not investment advice.

## Results in short

Full write-up with charts: [outputs/report/report.md](outputs/report/report.md). Score tables: `outputs/models/` (2020–2023) and `outputs/holdout/` (2024–2025).


Six models (ridge, elastic net, LightGBM, random forest, MLP, GRU), walk-forward on 2020–2023, then one
run on the untouched 2024–2025 holdout (43,733 news events).

| | Walk-forward 2020–2023 | Holdout 2024–2025 |
|---|---|---|
| Direction, best AUROC (0.50 = coin flip) | 0.512 | 0.515 |
| Size of move, baseline error | 0.4076 | 0.3679 |
| Size of move, best model error (LightGBM, all features) | 0.3835 | 0.3517 |

- Direction after news is not usefully predictable from sentiment, FinBERT, headline type or the price path.
- The size of the move is predictable; most of that comes from timing and volatility, some from the first
  price reaction, and a little from what the news says.
- Stocks give back about 40% of their intraday peak by the close, with or without news.

## Second study: overnight news, publication to the next open

For news published outside trading hours (48,742 events in 2016–2023), predict the stock's move from
its last price at publication to the next open, minus the market's move over the same window.
Set `STUDY = "overnight"` in `config.py`; results go to `outputs/overnight/`.

| LightGBM | Context only | Context + news content |
|---|---|---|
| Direction AUROC, walk-forward 2020–2023 | 0.551 | 0.577 |
| Direction AUROC, holdout 2024–2025 | 0.552 | 0.559 |
| Size error, walk-forward (baseline 0.5590) | 0.5389 | 0.5197 |
| Size error, holdout (baseline 0.5727) | 0.5511 | 0.5286 |

Size: what the news says helps in all six models, in development and in the holdout (2.7–5.2% less
error in the holdout). Direction: four models beat the coin flip in the holdout, but the extra
direction skill from news content seen in development did **not** hold up (no model's gain is
significant in the holdout). Two traps were found and fixed on the way: overnight events merged articles
published hours after the prediction time, and a stock's stale after-hours price made its catch-up
with the market at the open look predictable. Holdout results: `outputs/holdout_overnight/` (run once).

## Third study: what does the news add beyond prices? (overnight, with a 2026 final test)

`scripts/news_value.py`, the same overnight question as above with a stronger price baseline:

- **price:** the earlier context plus daily market features (momentum, RSI, moving averages, range,
  distance from the 52-week high, usual gap, earnings timing, the stock's usual news move), see
  `src/sentimove/market_features.py`.
- **+ content:** the word-based scores of the headlines published by the prediction time.
- **+ embeddings:** FinBERT's internal description of those headlines (768 numbers, averaged per
  event, reduced to 32 by PCA fitted on training years only), from `scripts/embed_headlines.py`.

Targets: direction, size of the move, and a **large move** (top 10% of training moves). Models: ridge
and LightGBM. Three tests, each training only on earlier years: walk-forward 2020–2023 (28,494 events),
the 2024–2025 holdout (16,000), and a **one-time final test on Jan–Nov 2026** (11,556), on data
downloaded after the design was frozen (`scripts/download_2026.py`, `scripts/build_2026.py`).

Error removed by adding the news (content + embeddings) to the price model, in % of the price model's
error; **bold** = significant after the day-block bootstrap and Holm correction:

| | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| Size of move, ridge | **+2.0%** | **+3.9%** | **+2.6%** |
| Size of move, LightGBM | **+1.6%** | **+1.3%** | **+1.7%** |
| Large move, ridge | **+3.0%** | **+4.5%** | **+2.3%** |
| Large move, LightGBM | +0.8% | +0.6% | **+1.1%** |
| Direction, LightGBM | **+0.8%** | +0.2% | −0.5% (worse) |

| LightGBM | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| Large move AUROC, price → price + news | 0.833 → 0.833 | 0.841 → 0.844 | 0.773 → 0.777 |
| Direction AUROC, price → price + news | 0.554 → 0.580 | 0.556 → 0.565 | 0.536 → 0.527 |
| Nightly long/short, % per night, price → price + news | 0.21 → 0.49 | 0.24 → 0.38 | 0.24 → 0.21 |
| Same, after 0.10% cost per leg | 0.01 → 0.29 | 0.04 → 0.18 | 0.04 → 0.01 |

The nightly long/short buys the top 20% of each night's events by predicted chance of going up and
sells the bottom 20%, measured on the move to the next open (nights with at least 10 events).

**What holds up.** The news reliably helps predict **how big** the overnight move will be and **whether
a large move is coming**, in all three test periods, including 2026, which nobody looked at while
designing the study. The embeddings carry most of that gain. The daily market features help even more
(+4% to +12% on size and large moves).

**What does not.** Help on **direction** shrinks over time and is gone in 2026, where adding the news
makes direction slightly worse. The nightly long/short made money before costs in every period, but
its gain from news disappeared in 2026, and after costs nothing is left. After-hours spreads are wider
than the cost assumed here, so even the earlier profits are optimistic.

**Caveats.** Earnings dates come from earnings headlines in the news itself. The 2024–2025 holdout was
run twice (before and after the market features were added); 2026 was run once (`outputs/news_value_2026/DONE`).
Results cover 100 heavily traded US stocks.

Results: `outputs/news_value/`, `outputs/news_value_holdout/`, `outputs/news_value_2026/`.

## What did not help (removed from the code)

These were tried on the overnight study, scored the same way as above, and did not help. Their code
and results were removed to keep the repository to the three studies; they remain in the git history
at commit `2c88e11` (`git show 2c88e11:scripts/<file>`).

- **LLM headline scores** (gpt-oss-20b via Groq, five stocks): no gain over the existing content
  scores (`scripts/llm_score.py`, `scripts/llm_experiment.py`).
- **He (2023) headline-sentiment method** (word and phrase counts, LASSO / SVM, five stocks): works only
  with same-day timing; with honest next-day timing its AUROC is 0.47–0.52, and every strategy loses
  to buy-and-hold (`scripts/thesis_replication.py`).
- **A bigger embedding model** (Qwen3-Embedding-0.6B, 5× FinBERT's size): ties FinBERT on 2020–2023.
- **Fine-tuned FinBERT** (all weights trained on our three targets, one model per year): weaker than the
  frozen embeddings and adds nothing on top of them; it overfits after one or two epochs
  (`scripts/finetune_finbert.py`).

Three different text models end at the same place, so with 100 stocks the headline signal looks used
up; more stocks (more training events) is the main thing left that could change that.
