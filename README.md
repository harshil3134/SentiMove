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
