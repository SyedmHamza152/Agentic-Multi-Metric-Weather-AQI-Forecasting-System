# Model Comparison Report

Generated (UTC): 2026-12-21T23:54:46.606650+00:00. Every number below was measured by `python -m agentweather.pipelines.training_pipeline`; nothing is estimated or copied from elsewhere.

## aqi

Status: **selected**. 'random_forest' has the best validation rmse (29.41 vs baseline 38.98)

Rows (complete 24 h targets): {'complete_origins': 14905, 'train': 10433, 'val': 2212, 'test': 2212, 'val_scored': 2164, 'test_scored': 2140}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 38.985 | 29.340 | 49.516 | 34.095 |
| ridge | ok | 29.544 | 23.430 | 38.989 | 27.593 |
| random_forest | ok | 29.413 | 22.859 | 41.516 | 28.801 |
| sarimax | ok | 38.692 | 30.231 | 50.506 | 34.889 |
| lstm | ok | 30.870 | 24.469 | 46.834 | 32.776 |

Selected (validation only): **random_forest**. 'random_forest' has the best validation rmse (29.41 vs baseline 38.98)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 13.382 | 39.014 |
| 3 | 20.973 | 39.123 |
| 6 | 28.041 | 39.254 |
| 12 | 31.716 | 39.266 |
| 18 | 31.756 | 38.714 |
| 24 | 31.942 | 38.447 |

## temperature

Status: **selected**. 'ridge' has the best validation rmse (1.956 vs baseline 2.538)

Rows (complete 24 h targets): {'complete_origins': 17520, 'train': 12264, 'val': 2604, 'test': 2604, 'val_scored': 2604, 'test_scored': 2604}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 2.538 | 1.885 | 1.355 | 0.940 |
| ridge | ok | 1.956 | 1.389 | 1.253 | 0.939 |
| random_forest | ok | 2.324 | 1.787 | 1.494 | 1.081 |
| sarimax | ok | 2.471 | 1.879 | 1.630 | 1.265 |
| lstm | ok | 2.131 | 1.502 | 1.485 | 1.168 |

Selected (validation only): **ridge**. 'ridge' has the best validation rmse (1.956 vs baseline 2.538)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.842 | 2.549 |
| 3 | 1.407 | 2.549 |
| 6 | 1.737 | 2.548 |
| 12 | 1.990 | 2.535 |
| 18 | 2.198 | 2.531 |
| 24 | 2.292 | 2.529 |

## precipitation

Status: **selected**. 'ridge' has the best validation rmse (0.8829 vs baseline 1.206)

Rows (complete 24 h targets): {'complete_origins': 17520, 'train': 12264, 'val': 2604, 'test': 2604, 'val_scored': 2604, 'test_scored': 2604}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 1.206 | 0.278 | 0.441 | 0.071 |
| ridge | ok | 0.883 | 0.270 | 0.313 | 0.094 |
| random_forest | ok | 0.888 | 0.271 | 0.314 | 0.079 |
| sarimax | ok | 0.901 | 0.225 | 0.316 | 0.109 |
| lstm | ok | 0.890 | 0.231 | 0.314 | 0.075 |

Selected (validation only): **ridge**. 'ridge' has the best validation rmse (0.8829 vs baseline 1.206)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.798 | 1.206 |
| 3 | 0.878 | 1.206 |
| 6 | 0.886 | 1.206 |
| 12 | 0.888 | 1.206 |
| 18 | 0.889 | 1.206 |
| 24 | 0.887 | 1.206 |

## rain_probability

Status: **selected**. 'random_forest' has the best validation brier (0.1169 vs baseline 0.1962)

Rows (complete 24 h targets): {'complete_origins': 17520, 'train': 12264, 'val': 2604, 'test': 2604, 'val_scored': 2604, 'test_scored': 2604}

Primary metric: **brier** (lower is better). Secondary metrics shown where they apply.

| Model | status | val brier | val MAE/F1 | test brier | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 0.196 | 0.388 | 0.099 | 0.218 |
| ridge | ok | 0.119 | 0.043 | 0.055 | 0.002 |
| random_forest | ok | 0.117 | 0.170 | 0.057 | 0.031 |
| sarimax | unavailable: SARIMAX is not applicable to rain_probability | | | | |
| lstm | ok | 0.126 | 0.074 | 0.061 | 0.001 |

Selected (validation only): **random_forest**. 'random_forest' has the best validation brier (0.1169 vs baseline 0.1962)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation brier for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.095 | 0.197 |
| 3 | 0.116 | 0.197 |
| 6 | 0.117 | 0.197 |
| 12 | 0.119 | 0.196 |
| 18 | 0.118 | 0.196 |
| 24 | 0.118 | 0.197 |

## humidity

Status: **selected**. 'ridge' has the best validation rmse (8.423 vs baseline 10.84)

Rows (complete 24 h targets): {'complete_origins': 17520, 'train': 12264, 'val': 2604, 'test': 2604, 'val_scored': 2604, 'test_scored': 2604}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 10.844 | 7.822 | 7.288 | 5.239 |
| ridge | ok | 8.423 | 6.148 | 6.649 | 5.102 |
| random_forest | ok | 8.505 | 6.097 | 6.210 | 4.561 |
| sarimax | ok | 10.272 | 8.124 | 8.423 | 6.702 |
| lstm | ok | 9.073 | 6.546 | 8.335 | 6.424 |

Selected (validation only): **ridge**. 'ridge' has the best validation rmse (8.423 vs baseline 10.84)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 3.869 | 10.898 |
| 3 | 6.466 | 10.900 |
| 6 | 7.660 | 10.900 |
| 12 | 8.606 | 10.851 |
| 18 | 9.259 | 10.801 |
| 24 | 9.851 | 10.768 |

## uv_index

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## wind_speed

Status: **selected**. 'random_forest' has the best validation rmse (0.8801 vs baseline 1.173)

Rows (complete 24 h targets): {'complete_origins': 17520, 'train': 12264, 'val': 2604, 'test': 2604, 'val_scored': 2604, 'test_scored': 2604}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 1.173 | 0.889 | 0.867 | 0.626 |
| ridge | ok | 0.884 | 0.684 | 0.647 | 0.484 |
| random_forest | ok | 0.880 | 0.680 | 0.660 | 0.494 |
| sarimax | ok | 0.926 | 0.700 | 0.700 | 0.537 |
| lstm | ok | 0.900 | 0.696 | 0.664 | 0.498 |

Selected (validation only): **random_forest**. 'random_forest' has the best validation rmse (0.8801 vs baseline 1.173)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.677 | 1.175 |
| 3 | 0.808 | 1.175 |
| 6 | 0.867 | 1.174 |
| 12 | 0.903 | 1.172 |
| 18 | 0.911 | 1.171 |
| 24 | 0.914 | 1.172 |

## wind_direction

Status: **selected**. 'ridge' has the best validation circ_mae (51.62 vs baseline 61.67)

Rows (complete 24 h targets): {'complete_origins': 17520, 'train': 12264, 'val': 2604, 'test': 2604, 'val_scored': 2604, 'test_scored': 2604}

Primary metric: **circ_mae** (lower is better). Secondary metrics shown where they apply.

| Model | status | val circ_mae | val MAE/F1 | test circ_mae | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 61.670 | 77.922 | 58.493 | 75.922 |
| ridge | ok | 51.622 | 68.646 | 50.227 | 67.972 |
| random_forest | ok | 60.215 | 78.315 | 55.922 | 73.616 |
| sarimax | unavailable: SARIMAX is not applicable to wind_direction | | | | |
| lstm | ok | 56.860 | 73.845 | 59.878 | 75.136 |

Selected (validation only): **ridge**. 'ridge' has the best validation circ_mae (51.62 vs baseline 61.67)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation circ_mae for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 26.654 | 61.695 |
| 3 | 43.079 | 61.683 |
| 6 | 50.690 | 61.685 |
| 12 | 54.282 | 61.685 |
| 18 | 55.469 | 61.596 |
| 24 | 57.171 | 61.734 |
