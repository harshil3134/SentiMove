# SentiMove results

Question: when news about a stock comes out, can we predict which way the stock moves next, and how much?

Data: Benzinga news with exact times and 5-minute prices from Alpaca, 100 heavily traded US stocks.
Scores below are for 71,033 news events in the test years 2020–2023; each year is
predicted by models trained only on earlier years. The years from 2024 on are a holdout that has not been used.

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

## Limits

- Results are for 100 heavily traded stocks; thinly traded stocks may behave differently.
- The prediction starts at the clock start (the next 5-minute bar, or the next open), not at the instant of publication.
- Benzinga's timestamp can trail the real event (a press release or an analyst note), so some reaction happens before the article.
- News in the last hour of trading has no 60-minute target and is left out of these scores.
- Summaries exist only from 2020 on, and never for the fastest headlines.
- The neural models use one fixed size each; only early stopping was tuned.
