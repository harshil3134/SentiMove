# SentiMove results

Question: when news about a stock comes out, can we predict which way the stock moves next, and how much?

Data: Benzinga news with exact times and 5-minute prices from Alpaca, 100 heavily traded US stocks.
Scores below are for 71,033 news events in the test years 2020–2023; each year is
predicted by models trained only on earlier years. The years from 2024 on are a holdout, kept out of
sections 1–8 (its one-time results: `outputs/holdout/`; section 9 shows the overnight study's holdout).

## Headline numbers

- **Direction:** the best AUROC of any model is 0.512 (0.500 is a coin flip). No model beats the coin flip in the significance test.
- **Size of the move:** the best model (LightGBM, all features) has an average error of 0.3835 percentage points against 0.4076 for the baseline, 5.9% lower.
- Feature groups: *context* = timing, earlier news and price before the article; *content* = what the article says (sentiment, FinBERT, headline type); *reaction* = price move between the article and the clock start.

## 1. Size of the move

![](fig1_size_error_removed.png)

Average error in percentage points (lower is better; baseline 0.4076):

| model | context | + content | + reaction | all three |
|---|---|---|---|---|
| ridge | 0.3968 | 0.3959 | 0.3952 | 0.3944 |
| elastic_net | 0.3978 | 0.3959 | 0.3952 | 0.3944 |
| lightgbm | 0.3874 | 0.3854 | 0.3845 | 0.3835 |
| random_forest | 0.3918 | 0.3922 | 0.3889 | 0.3895 |
| mlp | 0.3883 | 0.3896 | 0.3848 | 0.3869 |
| gru | 0.388 | 0.3905 | 0.385 | 0.3912 |

## 2. Direction

![](fig2_direction_auroc.png)

AUROC (0.50 = coin flip):

| model | context | + content | + reaction | all three |
|---|---|---|---|---|
| ridge | 0.5026 | 0.5044 | 0.5039 | 0.505 |
| elastic_net | 0.5027 | 0.5044 | 0.504 | 0.505 |
| lightgbm | 0.5082 | 0.5075 | 0.5097 | 0.5115 |
| random_forest | 0.5073 | 0.509 | 0.5085 | 0.5099 |
| mlp | 0.5051 | 0.5048 | 0.5102 | 0.5077 |
| gru | 0.5072 | 0.5068 | 0.5099 | 0.508 |

## 3. What each feature group adds

![](fig3_what_each_group_adds.png)

Share of error removed, in %. "(real)" = still significant after correcting for 24 comparisons per target
(day-block bootstrap, 2,000 resamples, Holm correction).

Size:

| model | content, given context | content, given context and reaction | reaction, given context | vs baseline |
|---|---|---|---|---|
| ridge | 0.28 (real) | 0.24 (real) | 0.4 (real) | 2.86 (real) |
| elastic_net | 0.49 (real) | 0.22 (real) | 0.64 (real) | 2.82 (real) |
| lightgbm | 0.56 (real) | 0.27 (real) | 0.77 (real) | 5.52 (real) |
| random_forest | -0.05 | -0.11 | 0.77 (real) | 4.17 (real) |
| mlp | -0.18 | -0.48 | 0.96 (real) | 4.76 (real) |
| gru | -0.38 | -1.29 | 0.79 (real) | 3.92 (real) |

Direction:

| model | content, given context | content, given context and reaction | reaction, given context | vs baseline |
|---|---|---|---|---|
| ridge | -0.04 | -0.04 | -0.0 | -0.06 |
| elastic_net | -0.04 | -0.04 | -0.0 | -0.06 |
| lightgbm | -0.02 | -0.0 | 0.01 | -0.01 |
| random_forest | 0.0 | 0.0 | 0.0 | -0.01 |
| mlp | -0.03 | -0.01 | -0.01 | -0.02 |
| gru | -0.1 | -0.07 | -0.03 | -0.1 |

## 4. Do stocks move more after news than at quiet times?

![](fig4_news_vs_quiet.png)

## 5. After the clock starts, does the stock follow the tone of the news?

![](fig5_path_by_tone.png)

Lines are averages over many events; the number of events is in each legend. Note the scale: the gaps between the
lines are a few hundredths of one percent, far smaller than a typical single move (0.2–0.6%), which is why no model
can call the direction of an individual event.

## 6. Spike and fade

![](fig6_path_by_first_reaction.png)

Peak = the largest move reached between the clock start and the close. Fade = how much of that peak was given back
by the close. Share given back = fade ÷ peak (median).

| session | kind | events | median_peak | median_fade | share_given_back | median_close |
|---|---|---|---|---|---|---|
| after the close | news | 18,488 | 1.692 | 0.647 | 0.405 | 0.934 |
| after the close | quiet time | 12,024 | 1.395 | 0.558 | 0.417 | 0.763 |
| before the open | news | 30,256 | 1.64 | 0.638 | 0.401 | 0.908 |
| before the open | quiet time | 25,456 | 1.437 | 0.577 | 0.413 | 0.783 |
| during trading | news | 75,165 | 0.845 | 0.31 | 0.4 | 0.451 |
| during trading | quiet time | 71,743 | 0.753 | 0.28 | 0.4 | 0.4 |

By headline type (news events only; each event is filed under its strongest type):

| headline type | events | median_peak | median_fade | share_given_back | median_close |
|---|---|---|---|---|---|
| analyst | 18,362 | 1.522 | 0.579 | 0.396 | 0.827 |
| earnings | 12,044 | 1.442 | 0.51 | 0.4 | 0.757 |
| says_down | 2,210 | 1.316 | 0.448 | 0.388 | 0.669 |
| says_up | 3,105 | 1.272 | 0.446 | 0.408 | 0.647 |
| guidance | 969 | 1.143 | 0.404 | 0.385 | 0.631 |
| reactive | 4,082 | 1.14 | 0.431 | 0.413 | 0.593 |
| merger | 6,769 | 1.134 | 0.418 | 0.4 | 0.59 |
| legal | 3,560 | 1.12 | 0.41 | 0.4 | 0.591 |
| product | 6,903 | 1.094 | 0.416 | 0.407 | 0.574 |
| other | 62,008 | 1.001 | 0.364 | 0.4 | 0.527 |
| options | 3,897 | 0.806 | 0.314 | 0.414 | 0.428 |

## 7. Where the best model works (LightGBM, all features)

By session:

| session | events | size_error | baseline_error | error_removed_% | direction_auroc |
|---|---|---|---|---|---|
| after the close | 11,310 | 0.5666 | 0.6015 | 5.8 | 0.516 |
| before the open | 17,184 | 0.5643 | 0.5914 | 4.6 | 0.504 |
| during trading | 42,539 | 0.2463 | 0.2625 | 6.2 | 0.511 |

By year:

| year | events | size_error | baseline_error | error_removed_% | direction_auroc |
|---|---|---|---|---|---|
| 2020 | 13,374 | 0.4871 | 0.5401 | 9.8 | 0.51 |
| 2021 | 18,094 | 0.3211 | 0.3368 | 4.7 | 0.522 |
| 2022 | 18,662 | 0.4069 | 0.4174 | 2.5 | 0.507 |
| 2023 | 20,903 | 0.3188 | 0.3361 | 5.2 | 0.508 |

By headline type (an event can have several types):

| headline type | events | size_error | baseline_error | error_removed_% | direction_auroc |
|---|---|---|---|---|---|
| guidance | 2,091 | 0.7328 | 0.8169 | 10.3 | 0.534 |
| options | 3,498 | 0.2393 | 0.2651 | 9.8 | 0.516 |
| earnings | 6,712 | 0.5613 | 0.6198 | 9.4 | 0.52 |
| reactive | 4,485 | 0.4757 | 0.5143 | 7.5 | 0.504 |
| says_down | 7,478 | 0.584 | 0.6308 | 7.4 | 0.501 |
| says_up | 10,959 | 0.5525 | 0.5959 | 7.3 | 0.514 |
| merger | 4,208 | 0.4516 | 0.4802 | 6.0 | 0.505 |
| analyst | 13,193 | 0.5239 | 0.555 | 5.6 | 0.517 |
| product | 5,487 | 0.3986 | 0.4157 | 4.1 | 0.506 |
| legal | 2,935 | 0.4076 | 0.4232 | 3.7 | 0.499 |

## 8. What the model uses

![](fig7_feature_importance.png)

## 9. Second study: overnight news, publication to the next open

For news published outside trading hours (before the open, after the close, weekends), predict the stock's move
from its last price at publication to the next open, minus the market's move over the same window. Features stop
at publication: context, plus the content of only the articles already published by then (`p_` columns). There is
no reaction group, because nothing can trade on the open before it happens.
Events: 28,494 in the development test years 2020–2023, and 16,000 in the holdout
(2024–2025), which was run once after the design was fixed.

**In short:** what the news says helps predict **how big** the move to the open is, in development and in the holdout.
It does **not** reliably help with **which way**: the extra direction skill from news content seen in development
did not hold up in the holdout. The models still beat the coin flip on direction, mostly using price context.

### Direction

![](fig8_overnight_direction.png)

| model | AUROC dev, context only | AUROC dev, + news content | AUROC holdout, context only | AUROC holdout, + news content |
|---|---|---|---|---|
| ridge | 0.5251 | 0.5584 | 0.516 | 0.5313 |
| elastic_net | 0.525 | 0.5619 | 0.5162 | 0.5317 |
| lightgbm | 0.5505 | 0.5774 | 0.552 | 0.5593 |
| random_forest | 0.5524 | 0.5766 | 0.5506 | 0.552 |
| mlp | 0.5433 | 0.5633 | 0.5492 | 0.5469 |
| gru | 0.5564 | 0.5749 | 0.5544 | 0.5541 |

How often the stock beat the market by the open, sorted by LightGBM's forecast (with news content):

| period | events | beat market, most bearish 10% | beat market, all events | beat market, most bullish 10% |
|---|---|---|---|---|
| development | 28,494 | 0.366 | 0.504 | 0.62 |
| holdout | 16,000 | 0.373 | 0.489 | 0.584 |

### Size of the move

![](fig9_overnight_size.png)

Average error in percentage points (baseline: 0.5590 in development, 0.5727 in the holdout).
LightGBM with news content: 0.5197 and 0.5286, i.e. 7.0% and
7.7% below the baseline.

| model | error dev, context only | error dev, + news content | error holdout, context only | error holdout, + news content |
|---|---|---|---|---|
| ridge | 0.5639 | 0.5586 | 0.5855 | 0.5651 |
| elastic_net | 0.5645 | 0.5473 | 0.5859 | 0.5654 |
| lightgbm | 0.5389 | 0.5197 | 0.5511 | 0.5286 |
| random_forest | 0.5476 | 0.5353 | 0.5622 | 0.5456 |
| mlp | 0.5453 | 0.5284 | 0.5637 | 0.5345 |
| gru | 0.5369 | 0.528 | 0.5503 | 0.5354 |

### What news content adds, given context

Share of error removed, in % (log loss for direction, average error for size). "(real)" = significant after the
Holm correction (day-block bootstrap, 2,000 resamples).

| model | direction dev | direction holdout | size dev | size holdout |
|---|---|---|---|---|
| ridge | -0.07 | -0.02 | 1.2 (real) | 3.49 (real) |
| elastic_net | 0.65 (real) | -0.06 | 3.07 (real) | 3.49 (real) |
| lightgbm | 0.7 (real) | 0.09 | 3.67 (real) | 4.09 (real) |
| random_forest | 0.7 (real) | 0.0 | 2.34 (real) | 2.96 (real) |
| mlp | 0.35 | -0.1 | 3.16 (real) | 5.18 (real) |
| gru | 0.28 | -0.1 | 1.73 (real) | 2.7 (real) |

### Holdout by session (LightGBM)

| session | AUROC, context only | AUROC, + news content | events | size error | baseline error |
|---|---|---|---|---|---|
| after the close | 0.536 | 0.53 | 7,621 | 0.6252 | 0.6842 |
| before the open | 0.565 | 0.582 | 8,379 | 0.4415 | 0.4721 |

### What the model uses

![](fig10_overnight_feature_importance.png)

For size, whether an earnings article is already out (`p_is_earnings`) is the single strongest input: earnings
news is followed by much bigger moves to the open (development median 1.08% after the close and 0.77% before the
open, against 0.36% and 0.32% for other news). For direction, price context dominates
(`since_prev_close`: the move between the close and publication tends to partly reverse by the open).

### Two traps found and fixed during development

1. **Later headlines leaked in.** All articles between a close and the next open share one clock start, so they were
   merged into one event; 40% of overnight events contained articles published after the prediction time (median 6.4
   hours later). The first run gave an AUROC of 0.63. Fix: the `p_` content features use only articles already out.
2. **Stale prices looked like a signal.** A stock with no after-hours trade keeps its 16:00 price while the market
   moves; at the open it catches up, which looked predictable (context-only AUROC 0.60). Fix: the market's move is
   measured from the stock's last trade, not from publication. Context-only AUROC fell to 0.55.

### Limits of this study

- The remaining context skill comes mostly from a reversal of the move before the article, likely thin
  after-hours and pre-market prices snapping back.
- The move happens largely in thin after-hours and pre-market trading with wide spreads: this shows the news is
  informative about the opening price, not that it could be traded profitably.
- The development direction gain from content (0.6–0.7% of log loss, three models) was most likely too optimistic,
  which is what the holdout is for.


## 10. Third study: what the news adds beyond prices

The overnight question of section 9, asked against a stronger price model (study 2's context plus daily
market features: momentum, RSI, moving averages, range, 52-week high, usual gap, earnings timing) and with
FinBERT embeddings of the headlines published by P. Ridge and LightGBM; each test period is predicted by
models trained only on earlier years. Test events: 2020–2023: 28,494, 2024–2025: 16,000, 2026: 11,556. The 2026 test was run once, on data downloaded
after the design was frozen.

![](fig11_news_value_gain_by_period.png)

Error removed by adding the news (word scores + embeddings) to the price model, in % of the price model's
error ("real" = significant after the day-block bootstrap and Holm correction):

| task | model | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| size | ridge | 2.0% (real) | 3.9% (real) | 2.6% (real) |
| size | lightgbm | 1.6% (real) | 1.3% (real) | 1.7% (real) |
| large | ridge | 3.0% (real) | 4.5% (real) | 2.3% (real) |
| large | lightgbm | 0.8% | 0.6% | 1.1% (real) |
| direction | ridge | 0.6% (real) | -0.1% | -0.5% (worse, real) |
| direction | lightgbm | 0.8% (real) | 0.2% | -0.5% (worse, real) |

![](fig12_news_value_direction_by_period.png)

![](fig13_news_value_ranking.png)

The nightly long/short buys the top 20% of each night's events by predicted chance of going up and sells
the bottom 20%, measured on the move to the next open (nights with at least 10 events).
After-hours spreads are wider than the cost assumed, so even the profits before 2026 are optimistic.


## 11. Fourth study: every relevant article (the all-news design)

A hand check of the data showed that studies 2 and 3 read only the first headline after the close (99.5%
of overnight events), often one not about the company, while the target held the reaction to every later
headline. Study 4 reads every relevant article known at the moment of prediction, after a relevance
filter (company named or only this stock tagged; filler, round-ups and other companies' news removed).

- **Explain:** all news since the close; the move from the close to the open. It measures how much of the
  overnight move the news accounts for. It is not a forecast.
- **Forecast:** the same news, plus prices up to 9:00; the move from 9:00 to the open. An honest forecast.
- **Intraday:** each news burst during trading, plus the day's earlier news; the next 60 minutes.

LightGBM, trained only on earlier years. The 2024–2025 and 2026 runs repeat periods that studies 1–3 had
already used.

![](fig14_all_news_direction.png)

Direction AUROC, price model → price + all news:

| design | target | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| Explain: close → open | minus SPY | 0.527 → 0.629 | 0.537 → 0.603 | 0.534 → 0.547 |
| Explain: close → open | minus beta × SPY | 0.532 → 0.633 | 0.540 → 0.612 | 0.538 → 0.556 |
| Explain: close → open | raw move | 0.528 → 0.612 | 0.520 → 0.595 | 0.536 → 0.555 |
| Forecast: 9:00 → open | minus SPY | 0.575 → 0.588 | 0.576 → 0.580 | 0.538 → 0.537 |
| Forecast: 9:00 → open | minus beta × SPY | 0.571 → 0.580 | 0.576 → 0.583 | 0.537 → 0.537 |
| Forecast: 9:00 → open | raw move | 0.599 → 0.606 | 0.590 → 0.586 | 0.550 → 0.543 |
| Intraday: next 60 min | minus SPY | 0.503 → 0.507 | 0.497 → 0.502 | 0.502 → 0.507 |
| Intraday: next 60 min | minus beta × SPY | 0.503 → 0.505 | 0.504 → 0.508 | 0.497 → 0.507 |
| Intraday: next 60 min | raw move | 0.511 → 0.508 | 0.503 → 0.509 | 0.503 → 0.500 |
| explain (no reaction articles) | minus SPY | 0.528 → 0.626 | 0.540 → 0.597 | 0.535 → 0.546 |

Large-move AUROC, price model → price + all news:

| design | target | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| Explain: close → open | minus SPY | 0.815 → 0.848 | 0.828 → 0.865 | 0.795 → 0.801 |
| Explain: close → open | minus beta × SPY | 0.815 → 0.857 | 0.832 → 0.875 | 0.804 → 0.819 |
| Explain: close → open | raw move | 0.824 → 0.840 | 0.835 → 0.875 | 0.842 → 0.854 |
| Forecast: 9:00 → open | minus SPY | 0.809 → 0.806 | 0.851 → 0.850 | 0.777 → 0.782 |
| Forecast: 9:00 → open | minus beta × SPY | 0.803 → 0.802 | 0.847 → 0.848 | 0.782 → 0.790 |
| Forecast: 9:00 → open | raw move | 0.809 → 0.812 | 0.849 → 0.843 | 0.786 → 0.792 |
| Intraday: next 60 min | minus SPY | 0.825 → 0.828 | 0.816 → 0.822 | 0.819 → 0.819 |
| Intraday: next 60 min | minus beta × SPY | 0.820 → 0.825 | 0.817 → 0.824 | 0.821 → 0.823 |
| Intraday: next 60 min | raw move | 0.815 → 0.813 | 0.819 → 0.821 | 0.823 → 0.823 |

Error removed by adding the news (minus SPY; ✓ = significant after the day-block bootstrap and Holm):

| design | task | 2020–2023 | 2024–2025 | 2026 |
|---|---|---|---|---|
| Explain: close → open | direction | +4.6% ✓ | +2.8% ✓ | -0.7% |
| Explain: close → open | large | +7.1% ✓ | +8.4% ✓ | +2.4% |
| Explain: close → open | size | +5.6% ✓ | +7.8% ✓ | +2.7% ✓ |
| Forecast: 9:00 → open | direction | +0.5% ✓ | +0.1% | -0.2% |
| Forecast: 9:00 → open | large | -0.1% | +0.1% | +0.7% |
| Forecast: 9:00 → open | size | +0.1% | +0.7% ✓ | +0.4% |
| Intraday: next 60 min | direction | +0.1% | +0.1% | +0.0% |
| Intraday: next 60 min | large | +0.6% ✓ | +1.1% ✓ | -0.4% |
| Intraday: next 60 min | size | +0.6% ✓ | +0.7% ✓ | +0.1% |
| explain (no reaction articles) | direction | +4.2% ✓ | +2.5% ✓ | -0.8% |
| explain (no reaction articles) | large | +4.9% ✓ | +9.3% ✓ | +1.7% |
| explain (no reaction articles) | size | +4.8% ✓ | +7.9% ✓ | +2.1% ✓ |

- With every relevant article, news explains a far larger part of the overnight move than in study 3
  (direction AUROC about 0.63, against 0.58). This holds without articles that report the move itself,
  and is strongest when the market is removed with beta × SPY.
- By 9:00 am pre-market trading has absorbed most of it, so the forecast design gains little.
- 2026 is weaker: the news feed changed (39% of 2026 articles stamped at exactly :01 or :31 past the hour,
  against 6% in 2025, and twice as many stock-mornings with news).

### During trading hours: why news does not predict the next hour

![](fig15_intraday_timing.png)

| window | events | auroc_all | auroc_strong_tone |
|---|---|---|---|
| 30 minutes before publication | 36,038 | 0.523 | 0.548 |
| 5 minutes before publication | 35,588 | 0.519 | 0.541 |
| publication to the next 5-minute bar | 35,656 | 0.513 | 0.525 |
| the next 60 minutes (vs the market) | 32,954 | 0.502 | 0.5 |

Headline tone lines up best with the price move in the 30 minutes **before** the article was published,
and not at all with the hour after. Benzinga often reports an event (a press release, an analyst note) a
few minutes after it came out, and the market has reacted by then. Overnight, the market is closed when
the news arrives, so its effect is still ahead and can be measured.


### During trading hours: the window around publication

The same question as the overnight explain design, for news during trading: the move from 30 minutes
before publication to 30 minutes after (minus SPY), with price features taken 30 minutes before.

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

Around an article, the news helps measure how big the move is (large moves +3–4% in 2020–2025, size
about +1.5–2%), but not its direction (AUROC 0.51–0.53), far weaker than overnight (0.63). With 5-minute
bars and Benzinga's timestamps, the reaction is mostly over, or happened earlier than the window.


## 12. When does the price react? A minute-by-minute look (1-minute bars)

1-minute prices for the 100 stocks and SPY (2016–2026), around 88,638 Benzinga articles and 1,463 SEC
filings published during trading hours (at least 35 minutes after the open and before the close).

![](fig16_minute_reaction.png)

On average, 80% (positive headlines) and 84% (negative headlines) of the move from 30 minutes before to
30 minutes after the article happens **before** it is published.

**Headline tone against the move in each window** (AUROC for strongly worded headlines; 0.50 = unrelated):

| window (minutes from publication) | Benzinga articles, all | Benzinga articles, no reaction articles | Benzinga articles, earnings |
|---|---|---|---|
| -30..-5 | 0.525 | 0.519 | 0.532 |
| -5..-1 | 0.534 | 0.528 | 0.531 |
| -1..+0 | 0.519 | 0.519 | 0.509 |
| +0..+1 | 0.507 | 0.507 | 0.496 |
| +1..+5 | 0.502 | 0.503 | 0.485 |
| +5..+30 | 0.506 | 0.506 | 0.513 |

The tone matches the move 1–5 minutes before publication best, and hardly at all afterwards.

### How late is Benzinga?

Two checks, both approximate. First, each SEC filing (exact time) against the first Benzinga headline on
the same event (same stock, matching keywords):

| SEC filing type | matched | Benzinga first | within 10 min | 10-60 min | over 1 hour | median gap (min) |
|---|---|---|---|---|---|---|
| deal / agreement | 244 | 33% | 21% | 11% | 36% | 7.2 |
| earnings | 4,253 | 70% | 22% | 4% | 4% | -2.8 |
| executive change | 638 | 41% | 24% | 10% | 25% | 2.9 |
| guidance / presentation | 832 | 28% | 30% | 14% | 28% | 6.2 |

For earnings, Benzinga usually publishes the company's press release minutes before the 8-K is filed. For
unscheduled news (executive changes, deals, guidance) it is often minutes, and a quarter to a third of the
time over an hour, behind.

Second, for 1,839 big moves (over 1% within ±30 minutes, the biggest 1-minute jump in the headline's
direction), where that jump fell relative to the article (jump before article 60%, after 35%; when before, median 14 min (middle half 5-22)):

| biggest 1-minute jump came | events | share |
|---|---|---|
| 6-30 min after the article | 468 | 25.4% |
| 1-5 min after | 174 | 9.5% |
| same minute | 95 | 5.2% |
| 1 min before | 93 | 5.1% |
| 2-5 min before | 190 | 10.3% |
| 6-15 min before | 326 | 17.7% |
| 16-30 min before | 493 | 26.8% |

**The delay is not fixed:** it varies by type of news and from story to story, so timestamps cannot be
corrected by a constant shift. Some articles also report a move rather than cause it ("shares see session
lows").

### What can still be used at publication

Starting the target at the price jump before the article would use information not available at that time
(look-ahead bias), so it can only *explain* jumps, not forecast them. What is known at publication is the
move of the previous 30 minutes. Whether the next 30 minutes continue it (moves over 0.5%):

| case | events | next 30 min continue the move | mean next-30-min move in that direction (%) |
|---|---|---|---|
| headline agrees with the earlier move | 3,332 | 51.6% | 0.062 |
| headline contradicts the earlier move | 2,259 | 47.2% | -0.018 |
| all articles | 18,029 | 49.3% | 0.023 |

When the headline confirms the move so far, it continues slightly (+0.06% on average); when it contradicts
it, it reverses slightly. Real but far smaller than trading costs, consistent with the intraday models
finding no tradeable direction signal.

## Limits

- Results are for 100 heavily traded stocks; thinly traded stocks may behave differently.
- The prediction starts at the clock start (the next 5-minute bar, or the next open), not at the instant of publication.
- Benzinga's timestamp can trail the real event (a press release or an analyst note), so some reaction happens before the article.
- News in the last hour of trading has no 60-minute target and is left out of these scores.
- Summaries exist only from 2020 on, and never for the fastest headlines.
- The neural models use one fixed size each; only early stopping was tuned.
