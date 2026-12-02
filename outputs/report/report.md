# SentiMove: does financial news move stock prices?

**Question.** When news about a company comes out, does what it says help predict how the stock moves
next, beyond what prices alone tell us? And when exactly does the price react?

**Data.** Benzinga news with exact publication times and 5-minute prices from Alpaca, for the 100 most
heavily traded US stocks plus SPY (the market), January 2016 to November 2026; for the timing analysis
also 1-minute prices and SEC filing times. Every move is measured against the market (stock minus SPY).

**Design.** Every study reads **every relevant article known at the moment of prediction**: articles about
the company (relevance filter), each scored for sentiment and turned into a FinBERT embedding, then
combined (counts, weighted average tones, extremes, headline types, the average embedding). Nothing
published after the prediction time is used.

**Method.** Five models (ridge, elastic net, LightGBM, random forest, MLP), each trained with prices only
and with prices plus the news. Models are trained only on earlier years: walk-forward test years
2020–2023, then the 2024–2025 holdout and the 2026 test. A gain counts as real only if it survives a day-block
bootstrap with Holm correction.

**This report has two parts.**
- **Part A, prediction studies (this file):** study 1, intraday (the 60 minutes after a news burst);
  study 2, overnight forecast (9:00 → open); study 3, overnight explain (close → open).
- **Part B, timing analysis ([`timing.md`](timing.md)):** when prices react around an article, minute by
  minute. It looks at prices on both sides of each article, so it explains rather than predicts.
- Also: [`earlier_design.md`](earlier_design.md), the first version of the studies, which read only one
  headline per event, and [`../tuning/tuning.md`](../tuning/tuning.md), the hyperparameter tuning check.

![](fig_studies_overview.png)

## Key findings

1. **Overnight, news explains a large part of the move (study 3).** Reading every relevant article
   published since the close, LightGBM's direction AUROC for the close-to-open move rises from
   0.53 → 0.63 in 2020–2023 and 0.54 → 0.60 in 2024–2025; large-move
   forecasts improve by +7.1% and +8.4%, size by
   +5.6% and +7.8%. Every model agrees.
2. **Most of it is priced in by 9:00 am (study 2).** A forecast made at 9:00 from the same news gains much
   less: direction AUROC 0.57 → 0.59 (2020–2023) and 0.58 → 0.58 (2024–2025).
3. **During trading hours, news does not predict direction (study 1):** AUROC 0.50 → 0.51
   (2020–2023). It helps a little with the size of the move. The reason is timing (Part B): 80–84% of the move
   around an article happens before Benzinga publishes it.
4. **Reading every article matters.** The earlier design read one headline per event and found a direction
   AUROC of 0.58 overnight; reading every relevant article gives 0.63
   ([`earlier_design.md`](earlier_design.md)).
5. **2026 is weaker in every study**, after a change in Benzinga's feed (39% of 2026 articles are stamped
   at exactly :01 or :31 past the hour, against 6% in 2025).
6. **Tuning does not change the picture:** an Optuna search for every model moves direction AUROC by at
   most about 0.005 ([`tuning.md`](../tuning/tuning.md)).

## Data and preprocessing

- **Articles.** 501,266 (stock, article) pairs from 349,251 Benzinga articles. A pair is *relevant* if the
  headline or summary names the company or only this stock is tagged, and it is not a round-up (more than
  5 stocks tagged, or "stocks moving in pre-market"-style headlines) or filler: 246,448 relevant pairs.
  Articles tagging one stock weigh 1, those tagging 2–5 stocks 0.5. About 3.5% report a move already
  made ("shares slide"); study 3 is also run without them.
- **Scores per article.** VADER compound score; Loughran–McDonald tone (positive − negative words) /
  (positive + negative + 1) and uncertainty words; FinBERT tone (P(positive) − P(negative)) and P(neutral);
  headline types (earnings, guidance, analyst, merger, legal, product, options, reactive, says up / down);
  whether it has a summary, tags a single stock, comes from the news desk. FinBERT embedding: the mean of
  the last hidden layer over the headline's tokens (768 numbers, at most 64 tokens).
- **One row per prediction.** Overnight (studies 2–3): one row per stock and trading morning with relevant
  news after the previous close and by 9:00 am. Intraday (study 1): one row per 5-minute clock start during
  trading hours with relevant news, with two blocks: this burst and the whole day so far. Per block: number
  of articles, weighted number, single-stock and reactive counts, articles in the last hour, hours since
  the first article, weighted average of each score, lowest and highest FinBERT and VADER tone, and whether
  any article has each headline type; plus the weighted average embedding, squeezed to 32 numbers by a PCA
  fitted on training years only.
- **Prices.** Stock and SPY return over the 5, 30 and 60 minutes before the prediction, the move since the
  open and since the previous close, 20-day volatility of daily returns, volume in the last 30 minutes
  against the usual pace; overnight also daily momentum (5, 20, 60 days), RSI, distance from the 20- and
  50-day averages and the 52-week high, the usual gap, earnings timing, and the stock's usual reaction to
  news. Calendar: weekday, days the market was closed, half days, minutes since the open, the stock's beta.
- **Targets.** Study 1: the stock's move over the 60 minutes after the clock start minus SPY's. Study 2:
  the move from the last price known at 9:00 to the open, minus SPY's from the time of that price. Study 3:
  previous close to the open, minus SPY's. Direction = above zero; size = absolute value; large move = above
  the 90th percentile of training-period sizes. Checks: minus beta × SPY (beta from the previous 250 days)
  and the raw move.
- **Gaps and scale.** Linear models and the MLP fill gaps with the training median, standardise every
  input and cap it at ±5 standard deviations; size models learn log(1 + size). LightGBM handles gaps itself.

| study | test period | rows | articles per row (mean) | rows with 2+ articles | median move (%) |
|---|---|---|---|---|---|
| Study 1: intraday | 2020–2023 | 32,955 | 1.06 | 4% | 0.28 |
| Study 1: intraday | 2024–2025 | 23,352 | 1.04 | 3% | 0.27 |
| Study 1: intraday | 2026 | 17,173 | 1.07 | 6% | 0.33 |
| Study 2: overnight forecast | 2020–2023 | 20,430 | 2.22 | 40% | 0.29 |
| Study 2: overnight forecast | 2024–2025 | 11,173 | 2.25 | 42% | 0.27 |
| Study 2: overnight forecast | 2026 | 9,935 | 2.61 | 54% | 0.33 |
| Study 3: overnight explain | 2020–2023 | 20,430 | 2.22 | 40% | 0.51 |
| Study 3: overnight explain | 2024–2025 | 11,173 | 2.25 | 42% | 0.48 |
| Study 3: overnight explain | 2026 | 9,935 | 2.61 | 54% | 0.68 |

![](fig_articles_per_morning.png)

The earlier design read only the first of these articles; here every one is read.

## Study 1: intraday

Each burst of relevant news during trading hours (articles with the same 5-minute clock start),
with every relevant article on the stock earlier that day, predicts the move over the next 60 minutes.
On "clean" rows (no further news on the stock within the hour) direction AUROC, same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.499 → 0.498 → 0.498 | 0.500 → 0.506 → 0.505 | 0.491 → 0.499 → 0.499 |
| elastic net | 0.499 → 0.498 → 0.498 | 0.501 → 0.505 → 0.505 | 0.491 → 0.499 → 0.499 |
| LightGBM | 0.501 → 0.500 → 0.503 | 0.499 → 0.502 → 0.500 | 0.503 → 0.507 → 0.509 |
| random forest | 0.504 → 0.507 → 0.498 | 0.497 → 0.507 → 0.499 | 0.499 → 0.500 → 0.503 |
| MLP | 0.502 → 0.499 → 0.499 | 0.506 → 0.508 → 0.510 | 0.488 → 0.491 → 0.504 |

![](fig_study1_direction.png)

**Direction AUROC** (0.50 = coin flip), prices only → + news scores → + headline embeddings:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.500 → 0.502 → 0.499 | 0.498 → 0.505 → 0.505 | 0.492 → 0.497 → 0.497 |
| elastic net | 0.500 → 0.501 → 0.498 | 0.498 → 0.506 → 0.505 | 0.492 → 0.497 → 0.497 |
| LightGBM | 0.503 → 0.504 → 0.507 | 0.497 → 0.501 → 0.502 | 0.502 → 0.501 → 0.507 |
| random forest | 0.505 → 0.508 → 0.500 | 0.495 → 0.507 → 0.502 | 0.498 → 0.495 → 0.500 |
| MLP | 0.504 → 0.501 → 0.502 | 0.502 → 0.509 → 0.512 | 0.489 → 0.490 → 0.500 |

**Large-move AUROC** (top 10% of training-period moves), same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.793 → 0.791 → 0.805 | 0.766 → 0.784 → 0.788 | 0.757 → 0.754 → 0.759 |
| elastic net | 0.795 → 0.799 → 0.806 | 0.766 → 0.784 → 0.789 | 0.762 → 0.761 → 0.765 |
| LightGBM | 0.825 → 0.827 → 0.828 | 0.816 → 0.821 → 0.822 | 0.819 → 0.820 → 0.819 |
| random forest | 0.822 → 0.821 → 0.820 | 0.816 → 0.819 → 0.819 | 0.818 → 0.810 → 0.808 |
| MLP | 0.820 → 0.813 → 0.811 | 0.813 → 0.811 → 0.808 | 0.804 → 0.797 → 0.785 |

**Size of the move**, mean absolute error in percentage points (lower is better), same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.301 → 0.302 → 0.299 | 0.279 → 0.278 → 0.277 | 0.336 → 0.336 → 0.335 |
| elastic net | 0.301 → 0.300 → 0.298 | 0.279 → 0.278 → 0.277 | 0.337 → 0.336 → 0.334 |
| LightGBM | 0.292 → 0.292 → 0.290 | 0.271 → 0.270 → 0.269 | 0.320 → 0.320 → 0.320 |
| random forest | 0.294 → 0.297 → 0.298 | 0.271 → 0.272 → 0.272 | 0.323 → 0.328 → 0.330 |
| MLP | 0.290 → 0.295 → 0.292 | 0.270 → 0.271 → 0.270 | 0.325 → 0.327 → 0.326 |

**Error removed by adding the news** (scores + embeddings) to the price model, in % of the price model's
error (log loss for direction and large moves, absolute error for size; ✓ = real after the day-block
bootstrap and Holm correction):

| task | model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| direction | ridge | -0.2% | -0.1% | -0.1% |
| direction | elastic net | -0.2% | -0.1% | -0.1% |
| direction | LightGBM | +0.1% | +0.1% | +0.0% |
| direction | random forest | +0.0% | +0.1% | -0.0% |
| direction | MLP | +0.0% | +0.1% | +0.0% |
| large move | ridge | +2.8% ✓ | +2.7% ✓ | +0.8% |
| large move | elastic net | +2.4% ✓ | +2.8% ✓ | +0.8% |
| large move | LightGBM | +0.6% ✓ | +1.1% ✓ | -0.4% |
| large move | random forest | -2.8% | -1.3% | -4.4% |
| large move | MLP | -1.6% | -1.1% | -4.7% |
| size | ridge | +0.7% ✓ | +0.8% ✓ | +0.3% |
| size | elastic net | +1.1% ✓ | +0.9% ✓ | +1.0% ✓ |
| size | LightGBM | +0.6% ✓ | +0.7% ✓ | +0.1% |
| size | random forest | -1.1% | -0.6% | -2.1% |
| size | MLP | -0.8% | +0.3% | -0.4% |

**What the embeddings add over the news scores alone:**

| model | direction, 2020–2023 | direction, 2024–2025 | direction, 2026 | large move, 2020–2023 | large move, 2024–2025 | large move, 2026 |
|---|---|---|---|---|---|---|
| ridge | -0.1% | -0.0% | -0.0% | +2.4% ✓ | +0.9% ✓ | +1.3% ✓ |
| elastic net | -0.1% | -0.0% | -0.0% | +1.7% ✓ | +0.9% ✓ | +1.3% ✓ |
| LightGBM | +0.0% | +0.1% | +0.0% | +0.2% | +0.2% | -0.4% |
| random forest | -0.0% | -0.0% | -0.0% | -1.0% | -0.7% | -1.3% |
| MLP | -0.0% | +0.0% | +0.0% | -0.5% | -0.7% | -2.1% |

**LightGBM by test year:**

| test | events | price | price + all news |
|---|---|---|---|
| 2020 | 6,190 | 0.496 | 0.499 |
| 2021 | 9,244 | 0.505 | 0.509 |
| 2022 | 8,460 | 0.510 | 0.518 |
| 2023 | 9,061 | 0.498 | 0.498 |
| 2024–2025 | 23,352 | 0.497 | 0.502 |
| 2026 | 17,173 | 0.502 | 0.507 |

**With and without an earnings article earlier that day** (LightGBM, 2020–2023):

| news | events | median move (%) | direction AUROC, price → all news | size error, price → all news |
|---|---|---|---|---|
| with an earnings article | 6,908 | 0.36 | 0.496 → 0.506 | 0.367 → 0.366 |
| without | 26,047 | 0.27 | 0.505 → 0.507 | 0.272 → 0.270 |

News does not predict the direction of the next hour, in any model or period. Its gains on large-move and
size forecasts are small (gains table above).

## Study 2: overnight forecast

All relevant news since the previous close, read at 9:00 am with prices up to 9:00, predicts the move from 9:00
to the open. This is the honest overnight forecast: everything it uses is known at 9:00.

![](fig_study2_direction.png)

**Direction AUROC** (0.50 = coin flip), prices only → + news scores → + headline embeddings:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.543 → 0.552 → 0.551 | 0.546 → 0.545 → 0.544 | 0.533 → 0.535 → 0.535 |
| elastic net | 0.542 → 0.544 → 0.543 | 0.546 → 0.545 → 0.544 | 0.534 → 0.535 → 0.535 |
| LightGBM | 0.575 → 0.588 → 0.588 | 0.576 → 0.580 → 0.580 | 0.538 → 0.540 → 0.537 |
| random forest | 0.574 → 0.584 → 0.579 | 0.580 → 0.576 → 0.577 | 0.536 → 0.533 → 0.530 |
| MLP | 0.574 → 0.574 → 0.565 | 0.575 → 0.576 → 0.567 | 0.544 → 0.544 → 0.544 |

**Large-move AUROC** (top 10% of training-period moves), same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.774 → 0.774 → 0.777 | 0.804 → 0.811 → 0.816 | 0.741 → 0.743 → 0.752 |
| elastic net | 0.773 → 0.773 → 0.779 | 0.804 → 0.810 → 0.816 | 0.741 → 0.744 → 0.753 |
| LightGBM | 0.809 → 0.810 → 0.806 | 0.851 → 0.850 → 0.850 | 0.777 → 0.778 → 0.782 |
| random forest | 0.801 → 0.799 → 0.800 | 0.849 → 0.849 → 0.849 | 0.776 → 0.776 → 0.777 |
| MLP | 0.804 → 0.795 → 0.791 | 0.841 → 0.832 → 0.834 | 0.759 → 0.763 → 0.758 |

**Size of the move**, mean absolute error in percentage points (lower is better), same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.286 → 0.287 → 0.285 | 0.262 → 0.260 → 0.258 | 0.288 → 0.286 → 0.285 |
| elastic net | 0.286 → 0.286 → 0.285 | 0.261 → 0.260 → 0.258 | 0.287 → 0.286 → 0.284 |
| LightGBM | 0.280 → 0.280 → 0.280 | 0.252 → 0.251 → 0.250 | 0.280 → 0.280 → 0.279 |
| random forest | 0.285 → 0.285 → 0.285 | 0.255 → 0.255 → 0.255 | 0.281 → 0.281 → 0.282 |
| MLP | 0.281 → 0.282 → 0.282 | 0.254 → 0.253 → 0.253 | 0.283 → 0.283 → 0.281 |

**Error removed by adding the news** (scores + embeddings) to the price model, in % of the price model's
error (log loss for direction and large moves, absolute error for size; ✓ = real after the day-block
bootstrap and Holm correction):

| task | model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| direction | ridge | +0.1% | +0.0% | -0.2% |
| direction | elastic net | -2.1% | -0.0% | -0.3% |
| direction | LightGBM | +0.5% ✓ | +0.1% | -0.2% |
| direction | random forest | +0.0% | -0.2% | -0.0% |
| direction | MLP | -0.8% | -0.4% | +0.2% |
| large move | ridge | +1.8% ✓ | +2.6% ✓ | +1.2% ✓ |
| large move | elastic net | +2.0% ✓ | +2.5% ✓ | +1.2% ✓ |
| large move | LightGBM | -0.1% | +0.1% | +0.7% |
| large move | random forest | -1.0% | -0.6% | -0.7% |
| large move | MLP | -2.0% | -0.9% | +0.4% |
| size | ridge | +0.4% ✓ | +1.4% ✓ | +1.2% ✓ |
| size | elastic net | +0.5% ✓ | +1.3% ✓ | +1.0% ✓ |
| size | LightGBM | +0.1% | +0.7% ✓ | +0.4% |
| size | random forest | -0.3% | +0.2% | -0.3% |
| size | MLP | -0.5% | +0.4% | +0.6% ✓ |

**What the embeddings add over the news scores alone:**

| model | direction, 2020–2023 | direction, 2024–2025 | direction, 2026 | large move, 2020–2023 | large move, 2024–2025 | large move, 2026 |
|---|---|---|---|---|---|---|
| ridge | +0.0% | -0.0% | -0.0% | +0.7% ✓ | +0.8% ✓ | +2.1% ✓ |
| elastic net | +0.3% ✓ | -0.0% | -0.1% | +1.0% ✓ | +0.8% ✓ | +2.0% ✓ |
| LightGBM | -0.1% | -0.0% | -0.1% | -0.6% | +0.0% | +0.8% ✓ |
| random forest | -0.2% | -0.0% | +0.0% | -0.4% | -0.4% | -0.4% |
| MLP | -0.3% | -0.5% | -0.1% | -0.6% | +0.0% | +0.5% |

**LightGBM by test year:**

| test | events | price | price + all news |
|---|---|---|---|
| 2020 | 4,633 | 0.594 | 0.605 |
| 2021 | 4,781 | 0.578 | 0.600 |
| 2022 | 5,355 | 0.568 | 0.582 |
| 2023 | 5,661 | 0.569 | 0.575 |
| 2024–2025 | 11,173 | 0.576 | 0.580 |
| 2026 | 9,935 | 0.538 | 0.537 |

Pre-market trading between the close and 9:00 has already absorbed much of the news, so the gain over
prices alone is small.

## Study 3: overnight explain

All relevant news since the previous close, with prices up to the close, against the move from the close to
the open. This is **not a forecast**: news keeps arriving during the move. It measures how much of the
overnight move the news accounts for (as in Boudoukh et al. 2019).

![](fig_study3_direction.png)

**Direction AUROC** (0.50 = coin flip), prices only → + news scores → + headline embeddings:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.534 → 0.621 → 0.622 | 0.538 → 0.597 → 0.600 | 0.537 → 0.546 → 0.543 |
| elastic net | 0.535 → 0.621 → 0.622 | 0.538 → 0.598 → 0.601 | 0.538 → 0.546 → 0.542 |
| LightGBM | 0.527 → 0.629 → 0.629 | 0.537 → 0.601 → 0.603 | 0.534 → 0.551 → 0.547 |
| random forest | 0.530 → 0.624 → 0.627 | 0.538 → 0.601 → 0.603 | 0.528 → 0.543 → 0.540 |
| MLP | 0.533 → 0.629 → 0.631 | 0.544 → 0.606 → 0.610 | 0.543 → 0.553 → 0.552 |

**Large-move AUROC** (top 10% of training-period moves), same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.802 → 0.835 → 0.838 | 0.811 → 0.847 → 0.856 | 0.784 → 0.785 → 0.790 |
| elastic net | 0.806 → 0.838 → 0.846 | 0.811 → 0.847 → 0.856 | 0.783 → 0.786 → 0.790 |
| LightGBM | 0.815 → 0.844 → 0.848 | 0.828 → 0.863 → 0.865 | 0.795 → 0.810 → 0.801 |
| random forest | 0.813 → 0.828 → 0.833 | 0.825 → 0.853 → 0.857 | 0.790 → 0.789 → 0.785 |
| MLP | 0.815 → 0.832 → 0.835 | 0.827 → 0.856 → 0.863 | 0.798 → 0.800 → 0.798 |

**Size of the move**, mean absolute error in percentage points (lower is better), same order:

| model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| ridge | 0.714 → 0.683 → 0.677 | 0.741 → 0.694 → 0.685 | 0.772 → 0.762 → 0.756 |
| elastic net | 0.712 → 0.685 → 0.677 | 0.741 → 0.693 → 0.685 | 0.773 → 0.763 → 0.756 |
| LightGBM | 0.700 → 0.669 → 0.661 | 0.722 → 0.675 → 0.666 | 0.756 → 0.734 → 0.736 |
| random forest | 0.709 → 0.688 → 0.682 | 0.729 → 0.693 → 0.690 | 0.765 → 0.756 → 0.757 |
| MLP | 0.695 → 0.670 → 0.667 | 0.712 → 0.679 → 0.669 | 0.757 → 0.744 → 0.750 |

**Error removed by adding the news** (scores + embeddings) to the price model, in % of the price model's
error (log loss for direction and large moves, absolute error for size; ✓ = real after the day-block
bootstrap and Holm correction):

| task | model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| direction | ridge | +3.3% ✓ | +2.0% ✓ | -1.1% |
| direction | elastic net | +3.0% ✓ | +1.9% ✓ | -1.5% |
| direction | LightGBM | +4.6% ✓ | +2.8% ✓ | -0.7% |
| direction | random forest | +4.1% ✓ | +2.6% ✓ | -0.1% |
| direction | MLP | +4.7% ✓ | +3.5% ✓ | -0.4% |
| large move | ridge | +7.5% ✓ | +10.4% ✓ | +2.1% |
| large move | elastic net | +7.9% ✓ | +10.4% ✓ | +1.6% |
| large move | LightGBM | +7.1% ✓ | +8.4% ✓ | +2.4% |
| large move | random forest | +5.0% ✓ | +8.4% ✓ | +0.7% |
| large move | MLP | +3.7% ✓ | +7.7% ✓ | +0.3% |
| size | ridge | +5.2% ✓ | +7.5% ✓ | +2.0% ✓ |
| size | elastic net | +5.0% ✓ | +7.5% ✓ | +2.2% ✓ |
| size | LightGBM | +5.6% ✓ | +7.8% ✓ | +2.7% ✓ |
| size | random forest | +3.8% ✓ | +5.4% ✓ | +1.1% |
| size | MLP | +4.0% ✓ | +6.0% ✓ | +0.9% |

**What the embeddings add over the news scores alone:**

| model | direction, 2020–2023 | direction, 2024–2025 | direction, 2026 | large move, 2020–2023 | large move, 2024–2025 | large move, 2026 |
|---|---|---|---|---|---|---|
| ridge | +0.2% ✓ | +0.2% ✓ | -0.2% | +1.1% ✓ | +2.2% ✓ | +1.5% ✓ |
| elastic net | +0.3% ✓ | +0.2% ✓ | -0.2% | +1.7% ✓ | +2.3% ✓ | +1.8% ✓ |
| LightGBM | +0.3% ✓ | +0.1% | -0.1% | +0.6% | +0.1% | -1.0% |
| random forest | +0.4% ✓ | +0.2% ✓ | +0.0% | +0.8% ✓ | +0.8% ✓ | -0.6% |
| MLP | +0.7% ✓ | +0.5% ✓ | +0.1% | +0.1% | +0.9% | -0.3% |

**LightGBM by test year:**

| test | events | price | price + all news |
|---|---|---|---|
| 2020 | 4,633 | 0.528 | 0.643 |
| 2021 | 4,781 | 0.512 | 0.641 |
| 2022 | 5,355 | 0.531 | 0.616 |
| 2023 | 5,661 | 0.527 | 0.618 |
| 2024–2025 | 11,173 | 0.537 | 0.603 |
| 2026 | 9,935 | 0.534 | 0.547 |

**Target versions and the check without reaction headlines** (LightGBM, direction AUROC, price → all news):

| target | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|
| minus SPY | 0.527 → 0.629 | 0.537 → 0.603 | 0.534 → 0.547 |
| minus beta × SPY | 0.532 → 0.633 | 0.540 → 0.612 | 0.538 → 0.556 |
| raw move | 0.528 → 0.612 | 0.520 → 0.595 | 0.536 → 0.555 |
| minus SPY, no reaction headlines | 0.528 → 0.626 | 0.540 → 0.597 | 0.535 → 0.546 |

**With and without an earnings article** (LightGBM, 2020–2023):

| news | events | median move (%) | direction AUROC, price → all news | size error, price → all news |
|---|---|---|---|---|
| with an earnings article | 2,744 | 1.26 | 0.507 → 0.649 | 1.590 → 1.491 |
| without | 17,686 | 0.46 | 0.530 → 0.626 | 0.562 → 0.533 |

## Part B: when do prices react? (`timing.md`)

The timing analysis is kept separate because it looks at prices on both sides of each article, so it
explains rather than predicts. With 1-minute bars, 80–84% of the move around a trading-hours article
happens before the article is published; headline tone matches the move 1–5 minutes before publication
(AUROC 0.534 for strongly worded headlines) and hardly at all after (0.507). Benzinga's delay behind the
real event is irregular: it is first on earnings (press releases) but often minutes to hours behind on
other news (checked against SEC filing times). Full analysis: [`timing.md`](timing.md).

## Conclusion

Financial news clearly moves stock prices. When the market is closed, reading every relevant article
published overnight explains a substantial part of the move to the next open, in direction, size and the
chance of a large move, with every model and in every test period. But the effect is quickly priced in. By
9:00 am pre-market trading has absorbed most of it, and during trading hours prices react before the news
article is even published, because the information reaches the market first through other channels. So
news is valuable for understanding and for measuring risk (how big a move will be, whether a large move is
coming), but with a public news feed like Benzinga it does not give a forecast of direction that can be
traded after costs.

## Limits

- **Stocks:** 100 heavily traded US stocks; thinly traded stocks may behave differently.
- **One news source:** Benzinga via Alpaca. Its delay behind the real event is irregular (Part B); faster
  sources (press-release wires, Dow Jones, Bloomberg) have no free history.
- **Reused test periods:** the 2024–2025 holdout and the 2026 test were already used by the earlier design, so
  here they are reruns of periods already seen, not fresh tests.
- **2026 news feed:** Benzinga's 2026 feed looks different (39% of articles stamped at exactly :01 or :31
  past the hour against 6% in 2025, twice as many stock-mornings with news), which weakens 2026 results.
- **Relevance filter:** keyword-based (company names, round-up and filler patterns); checked by hand on
  random samples but not perfect.
- **Earnings dates** are taken from earnings headlines in the news itself.
- **No GRU:** the earlier design's GRU read the price bars before each prediction, which these tables do
  not hold.
- **Side experiments that did not help** (LLM headline scores, the He 2023 word-count method, a larger
  embedding model, fine-tuned FinBERT) are described in the README; their code is in git history.
