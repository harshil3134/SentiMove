# Hyperparameter tuning and LightGBM input changes (study 4, overnight)

Development years only: walk-forward 2020–2023. The 2024–2025 holdout and the 2026 test were already run
once with the current settings and are **not** used here (choosing settings by them would leak).

**How settings were chosen.** Inside each walk-forward fold, Optuna (TPE) searched each model's settings,
scoring each try by its loss on the last two *training* years (each predicted from the years before it).
The current setting was always the first try. LightGBM: 50 tries (learning rate, leaves, rows per leaf,
features and rows per tree, L1/L2, extra-trees, path smoothing, bins) with early stopping; random forest
and MLP 12, ridge and elastic net 15. The winner was refitted on the whole training period and scored on
the unseen test year. Gains below are in log loss (up/down, large move) or mean absolute error (size);
✓ = real after the day-block bootstrap and Holm correction.

![](fig17_tuning.png)

**Summary.** Tuning changes up/down AUROC by at most ±0.005 for most models, so the results of
studies 1–4 are not an artefact of under-tuned models. LightGBM was already close to its best (+0.002 on
both designs; small but real gains in log loss on the forecast design). The models whose small grids were
weakest gain most: random forest (large moves +2–2.6% log loss) and, on the forecast design, elastic net
(0.543 → 0.558, where its old grid shrank the news weights away). None of the LightGBM input changes beat
plain tuned LightGBM: ranking inputs within each morning and volatility-scaling the size target lose the
raw size information and hurt large-move and size forecasts by 2–7%; the stock as an input, recent-year
weighting and 16 or 64 embedding dimensions are within noise. After tuning, the news gain is unchanged on
the explain design (AUROC about 0.53 → 0.63 for every model) and still small on the forecast design.

## explain (close → open)

### Current vs tuned, price + all news

| model | up/down AUROC | up/down log loss | large-move AUROC | large log loss | size MAE | size gain |
|---|---|---|---|---|---|---|
| ridge | 0.622 → 0.623 | +0.11% ✓ | 0.838 → 0.842 | +0.52% ✓ | 0.677 → 0.678 | -0.17% |
| elastic_net | 0.622 → 0.621 | +0.12% | 0.846 → 0.843 | -0.48% | 0.677 → 0.680 | -0.49% |
| lightgbm | 0.629 → 0.631 | +0.18% | 0.848 → 0.850 | +0.55% | 0.661 → 0.660 | +0.23% |
| random_forest | 0.627 → 0.630 | +0.57% ✓ | 0.833 → 0.844 | +2.58% ✓ | 0.682 → 0.671 | +1.56% ✓ |
| mlp | 0.631 → 0.632 | -0.07% | 0.835 → 0.830 | -2.55% | 0.667 → 0.668 | -0.14% |

### Does tuning change what news adds?

| model | settings | AUROC price → price + news | news gain, up/down | news gain, large | news gain, size |
|---|---|---|---|---|---|
| ridge | current | 0.534 → 0.622 | +3.28% ✓ | +7.51% ✓ | +5.19% ✓ |
| ridge | tuned | 0.533 → 0.623 | +3.35% ✓ | +7.86% ✓ | +5.04% ✓ |
| elastic_net | current | 0.535 → 0.622 | +3.05% ✓ | +7.94% ✓ | +4.96% ✓ |
| elastic_net | tuned | 0.534 → 0.621 | +3.15% ✓ | +7.55% ✓ | +4.69% ✓ |
| lightgbm | current | 0.527 → 0.629 | +4.58% ✓ | +7.07% ✓ | +5.56% ✓ |
| lightgbm | tuned | 0.529 → 0.631 | +4.63% ✓ | +7.54% ✓ | +5.68% ✓ |
| random_forest | current | 0.530 → 0.627 | +4.11% ✓ | +4.98% ✓ | +3.84% ✓ |
| random_forest | tuned | 0.529 → 0.630 | +4.69% ✓ | +5.85% ✓ | +4.37% ✓ |
| mlp | current | 0.533 → 0.631 | +4.70% ✓ | +3.68% ✓ | +3.97% ✓ |
| mlp | tuned | 0.532 → 0.632 | +4.64% ✓ | +2.43% ✓ | +4.32% ✓ |

### LightGBM input changes (each with its own search; gains vs tuned LightGBM)

| version | up/down AUROC | vs tuned | large AUROC | vs tuned  | size MAE | vs tuned   |
|---|---|---|---|---|---|---|
| current | 0.629 |  | 0.848 |  | 0.661 |  |
| tuned | 0.631 |  | 0.850 |  | 0.660 |  |
| +ticker | 0.629 | -0.23% | 0.847 | -0.70% | 0.660 | -0.06% |
| ranked | 0.630 | -0.07% | 0.808 | -7.01% | 0.683 | -3.52% |
| pca16 | 0.630 | -0.02% | 0.851 | +0.19% | 0.664 | -0.55% |
| pca64 | 0.632 | +0.12% | 0.850 | -0.34% | 0.662 | -0.32% |
| recent-weighted | 0.629 | -0.15% | 0.847 | -0.85% | 0.662 | -0.33% |
| vol-scaled |  |  |  |  | 0.680 | -3.07% |

## forecast (9:00 → open)

### Current vs tuned, price + all news

| model | up/down AUROC | up/down log loss | large-move AUROC | large log loss | size MAE | size gain |
|---|---|---|---|---|---|---|
| ridge | 0.551 → 0.556 | +0.32% ✓ | 0.777 → 0.783 | +0.58% ✓ | 0.285 → 0.285 | +0.01% |
| elastic_net | 0.543 → 0.558 | +2.47% ✓ | 0.779 → 0.784 | +0.69% ✓ | 0.285 → 0.285 | +0.01% |
| lightgbm | 0.588 → 0.590 | +0.24% ✓ | 0.806 → 0.812 | +0.86% ✓ | 0.280 → 0.279 | +0.38% ✓ |
| random_forest | 0.579 → 0.584 | +0.42% ✓ | 0.800 → 0.804 | +2.18% ✓ | 0.285 → 0.283 | +0.80% ✓ |
| mlp | 0.565 → 0.560 | -0.29% | 0.791 → 0.796 | +0.67% | 0.282 → 0.282 | +0.11% |

### Does tuning change what news adds?

| model | settings | AUROC price → price + news | news gain, up/down | news gain, large | news gain, size |
|---|---|---|---|---|---|
| ridge | current | 0.543 → 0.551 | +0.07% | +1.84% ✓ | +0.39% ✓ |
| ridge | tuned | 0.542 → 0.556 | +0.33% ✓ | +2.41% ✓ | +0.39% ✓ |
| elastic_net | current | 0.542 → 0.543 | -2.07% | +1.98% ✓ | +0.52% ✓ |
| elastic_net | tuned | 0.542 → 0.558 | +0.35% ✓ | +2.21% ✓ | +0.53% ✓ |
| lightgbm | current | 0.575 → 0.588 | +0.46% ✓ | -0.14% | +0.07% |
| lightgbm | tuned | 0.581 → 0.590 | +0.47% ✓ | +0.48% | +0.51% ✓ |
| random_forest | current | 0.574 → 0.579 | +0.00% | -1.05% | -0.26% |
| random_forest | tuned | 0.576 → 0.584 | +0.33% ✓ | -0.43% | +0.00% |
| mlp | current | 0.574 → 0.565 | -0.76% | -2.02% | -0.50% |
| mlp | tuned | 0.570 → 0.560 | -0.82% | -1.70% | -0.82% |

### LightGBM input changes (each with its own search; gains vs tuned LightGBM)

| version | up/down AUROC | vs tuned | large AUROC | vs tuned  | size MAE | vs tuned   |
|---|---|---|---|---|---|---|
| current | 0.588 |  | 0.806 |  | 0.280 |  |
| tuned | 0.590 |  | 0.812 |  | 0.279 |  |
| +ticker | 0.584 | -0.39% | 0.810 | -0.06% | 0.280 | -0.49% |
| ranked | 0.569 | -0.93% | 0.777 | -4.77% | 0.289 | -3.79% |
| pca16 | 0.593 | +0.16% | 0.811 | -0.16% | 0.279 | -0.25% |
| pca64 | 0.591 | +0.06% | 0.811 | -0.23% | 0.279 | -0.21% |
| recent-weighted | 0.589 | -0.02% | 0.809 | -0.46% | 0.280 | -0.29% |
| vol-scaled |  |  |  |  | 0.285 | -2.34% |

## Settings LightGBM chose (median over the four years)

| design | task | trees | learning rate | leaves | min rows per leaf | features per tree | rows per tree | extra trees |
|---|---|---|---|---|---|---|---|---|
| explain | direction | 157 | 0.034 | 52 | 72 | 0.69 | 0.89 | 25% |
| explain | large | 466 | 0.024 | 22 | 73 | 0.78 | 0.69 | 100% |
| explain | size | 317 | 0.025 | 39 | 57 | 0.75 | 0.7 | 0% |
| forecast | direction | 393 | 0.02 | 25 | 109 | 0.87 | 0.74 | 25% |
| forecast | large | 476 | 0.033 | 10 | 90 | 0.57 | 0.88 | 75% |
| forecast | size | 559 | 0.039 | 9 | 70 | 0.64 | 0.96 | 25% |
