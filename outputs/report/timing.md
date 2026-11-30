# SentiMove, Part B: when do prices react to news?

Part A (`report.md`) asks whether news helps **predict** a stock's next move, using only what was known
at the time. Part B asks a different question: during trading hours, **when** does the price react to
an article, before or after it is published? Every analysis here looks at prices on both sides of the
article, so **none of it is a forecast**; it explains why intraday prediction fails.

Data: the Benzinga articles of Part A (relevance-filtered), SEC 8-K/6-K filings with acceptance times to
the second (15,942 filings, `data/edgar.py`), 5-minute bars, and 1-minute bars for the 100 stocks and SPY
(2016–2026, `data/minute_bars.py`). Run with `python run_timing.py`.

## B1. Around an article: the 30 minutes before and after (5-minute bars, models)

For each news burst during trading: the move from 30 minutes before publication to 30 minutes after
(minus SPY), with price features taken 30 minutes before, and the same news features as study 4.
LightGBM; price model → price + all news.

| window | period | direction AUROC | large move | size |
|---|---|---|---|---|
| publication → +30 min | 2020–2023 | 0.504 → 0.516 | +1.7% ✓ | +1.7% ✓ |
| −30 min → publication | 2020–2023 | 0.511 → 0.527 | +3.2% ✓ | +1.5% ✓ |
| −30 → +30 min | 2020–2023 | 0.510 → 0.524 | +3.3% ✓ | +1.5% ✓ |
| −30 → +30, no reaction articles | 2020–2023 | 0.510 → 0.519 | +2.2% ✓ | +1.4% ✓ |
| publication → +30 min | 2024–2025 | 0.501 → 0.505 | +3.1% ✓ | +1.6% ✓ |
| −30 min → publication | 2024–2025 | 0.525 → 0.524 | +2.9% ✓ | +1.0% ✓ |
| −30 → +30 min | 2024–2025 | 0.525 → 0.521 | +4.4% ✓ | +1.9% ✓ |
| −30 → +30, no reaction articles | 2024–2025 | 0.525 → 0.516 | +4.3% ✓ | +1.5% ✓ |
| publication → +30 min | 2026 | 0.498 → 0.504 | +0.4% | +0.6% ✓ |
| −30 min → publication | 2026 | 0.518 → 0.513 | +0.8% | +0.4% |
| −30 → +30 min | 2026 | 0.522 → 0.514 | +0.6% | +0.6% |
| −30 → +30, no reaction articles | 2026 | 0.522 → 0.521 | +0.7% | +0.6% ✓ |

Around an article, news helps measure how big the move is (large moves +3–4% in 2020–2025, size about
+1.5–2%), but not its direction (AUROC 0.51–0.53), far weaker than the overnight close → open move (0.63).

## B2. Headline tone against the move before and after publication (5-minute bars)

![](fig15_intraday_timing.png)

| window | events | auroc_all | auroc_strong_tone |
|---|---|---|---|
| 30 minutes before publication | 36,038 | 0.523 | 0.548 |
| 5 minutes before publication | 35,588 | 0.519 | 0.541 |
| publication to the next 5-minute bar | 35,656 | 0.513 | 0.525 |
| the next 60 minutes (vs the market) | 32,954 | 0.502 | 0.5 |

## B3. Minute by minute (1-minute bars)

![](fig16_minute_reaction.png)

On average, 80% (positive headlines) and 84% (negative headlines) of the move from 30 minutes before to
30 minutes after the article happens **before** it is published. Tone against the move in each window
(AUROC, strongly worded headlines):

| minutes from publication | Benzinga articles, all | Benzinga articles, no reaction articles | Benzinga articles, earnings |
|---|---|---|---|
| -30..-5 | 0.525 | 0.519 | 0.532 |
| -5..-1 | 0.534 | 0.528 | 0.531 |
| -1..+0 | 0.519 | 0.519 | 0.509 |
| +0..+1 | 0.507 | 0.507 | 0.496 |
| +1..+5 | 0.502 | 0.503 | 0.485 |
| +5..+30 | 0.506 | 0.506 | 0.513 |

## B4. How late is Benzinga?

Each SEC filing (exact time) against the first Benzinga headline on the same event (same stock, matching
keywords; approximate):

| SEC filing type | matched | Benzinga first | within 10 min | 10-60 min | over 1 hour | median gap (min) |
|---|---|---|---|---|---|---|
| deal / agreement | 244 | 33% | 21% | 11% | 36% | 7.2 |
| earnings | 4,253 | 70% | 22% | 4% | 4% | -2.8 |
| executive change | 638 | 41% | 24% | 10% | 25% | 2.9 |
| guidance / presentation | 832 | 28% | 30% | 14% | 28% | 6.2 |

For earnings, Benzinga usually publishes the company's press release minutes before the 8-K is filed. For
unscheduled news it is often minutes, and a quarter to a third of the time over an hour, behind. Too few
filings fall in trading hours (about 1–2 per stock per year) to model them directly.

For 1,839 big moves (over 1% within ±30 minutes), where the biggest 1-minute jump in the headline's
direction fell (jump before article 60%, after 35%; when before, median 14 min (middle half 5-22)):

| biggest 1-minute jump came | events | share |
|---|---|---|
| 6-30 min after the article | 468 | 25.4% |
| 1-5 min after | 174 | 9.5% |
| same minute | 95 | 5.2% |
| 1 min before | 93 | 5.1% |
| 2-5 min before | 190 | 10.3% |
| 6-15 min before | 326 | 17.7% |
| 16-30 min before | 493 | 26.8% |

**The delay is not fixed:** it varies by type of news and from story to story, so it cannot be corrected
by shifting timestamps. Some articles report a move rather than cause it ("shares see session lows").

## B5. What is still usable at publication

Starting a target at the price jump before the article would use information not available at that time
(look-ahead bias). What *is* known at publication is the move of the previous 30 minutes. Whether the
next 30 minutes continue it (moves over 0.5%):

| case | events | next 30 min continue the move | mean next-30-min move in that direction (%) |
|---|---|---|---|
| headline agrees with the earlier move | 3,332 | 51.6% | 0.062 |
| headline contradicts the earlier move | 2,259 | 47.2% | -0.018 |
| all articles | 18,029 | 49.3% | 0.023 |

When the headline confirms the move so far, it continues slightly (+0.06%); when it contradicts it, it
reverses slightly. Real, but far smaller than trading costs.

## Summary

During trading hours, most of the price reaction comes before the Benzinga article appears: the
information reaches the market first through other channels (the original press release, filings,
analyst notes, other traders), and Benzinga's delay is irregular. That is why the intraday prediction
studies find no direction signal, while overnight, when the market is closed as news arrives, the effect
of news is large and measurable (Part A, study 4).
