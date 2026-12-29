# Model Comparison Report

Source: `python -m agentweather.pipelines.training_pipeline` run on the repository's real data (CSV backend, local
model registry, `statsmodels` + CUDA `torch` installed). Every number comes from that run; nothing is estimated.
The canonical machine-generated copy is `reports/model_comparison.md`; this file adds the reading notes below.

## Read this before trusting any number

- **Evaluation windows are still modest.** Weather metrics now have ~2 years of hourly data: 14,908–17,664 complete
  origins, split 70/15/15 with a 24 h purge gap, giving ~2,200 validation and ~2,200 test origins each. That is a real
  improvement over the first run, but the test period is still only ~3 months and covers one season.
- **SARIMAX and LSTM ran this time.** They were `unavailable` in the previous report because `statsmodels`/`torch`
  were not installed in that environment. LSTM trained on the local GPU (torch 2.11.0+cu128).
- **SARIMAX is not applicable to rain_probability or wind_direction** (binary event / circular target); those rows
  correctly show `unavailable` by design, not by missing packages.
- **uv_index has insufficient_data**: only 68 complete training rows (need 168). Open-Meteo history has almost no UV
  coverage yet; it will train once UV history accumulates.
- **No challenger replaced the registered v1 models.** Every winner beat its baseline on validation, but none beat the
  already-registered model by the required 5 % margin (they were trained on the same data, so scores are within ~0.1 %).
  The incumbent registry models remain the deployed ones; statuses below are `selected_not_registered`.
- **US AQI comes from PM2.5 only** (the OpenAQ station reports no other pollutant), so it is a lower bound of the true AQI.

## Results

## aqi

Status: **selected_not_registered**. 'random_forest' has the best validation rmse (29.38 vs baseline 38.92)

Rows (complete 24 h targets): {'complete_origins': 14908, 'train': 10435, 'val': 2212, 'test': 2213, 'val_scored': 2164, 'test_scored': 2141}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 38.925 | 29.310 | 49.548 | 34.126 |
| ridge | ok | 29.500 | 23.411 | 41.637 | 28.966 |
| random_forest | ok | 29.381 | 22.845 | 42.940 | 29.758 |
| sarimax | ok | 38.640 | 30.184 | 50.539 | 34.915 |
| lstm | ok | 31.224 | 24.909 | 47.957 | 33.257 |

Selected (validation only): **random_forest**. 'random_forest' has the best validation rmse (29.38 vs baseline 38.92)
Registry: challenger 29.38 does not beat registered model 29.37 by 5%; version: None

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 13.383 | 39.018 |
| 3 | 20.965 | 39.133 |
| 6 | 28.028 | 39.254 |
| 12 | 31.608 | 39.144 |
| 18 | 31.758 | 38.544 |
| 24 | 31.911 | 38.442 |

## temperature

Status: **selected_not_registered**. 'lstm' has the best validation rmse (1.894 vs baseline 2.498)

Rows (complete 24 h targets): {'complete_origins': 17664, 'train': 12364, 'val': 2626, 'test': 2626, 'val_scored': 2626, 'test_scored': 2626}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 2.498 | 1.829 | 1.376 | 0.964 |
| ridge | ok | 1.937 | 1.368 | 1.422 | 1.015 |
| random_forest | ok | 2.310 | 1.770 | 1.483 | 1.074 |
| sarimax | ok | 2.433 | 1.841 | 1.654 | 1.281 |
| lstm | ok | 1.894 | 1.415 | 1.481 | 1.140 |

Selected (validation only): **lstm**. 'lstm' has the best validation rmse (1.894 vs baseline 2.498)
Registry: challenger 1.894 does not beat registered model 1.936 by 5%; version: None

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 1.223 | 2.501 |
| 3 | 1.422 | 2.501 |
| 6 | 1.617 | 2.499 |
| 12 | 1.923 | 2.497 |
| 18 | 2.098 | 2.497 |
| 24 | 2.268 | 2.497 |

## precipitation

Status: **selected_not_registered**. 'ridge' has the best validation rmse (0.8797 vs baseline 1.201)

Rows (complete 24 h targets): {'complete_origins': 17664, 'train': 12364, 'val': 2626, 'test': 2626, 'val_scored': 2626, 'test_scored': 2626}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 1.201 | 0.277 | 0.439 | 0.070 |
| ridge | ok | 0.880 | 0.269 | 0.313 | 0.098 |
| random_forest | ok | 0.885 | 0.271 | 0.313 | 0.076 |
| sarimax | ok | 0.898 | 0.224 | 0.314 | 0.108 |
| lstm | ok | 0.883 | 0.244 | 0.312 | 0.079 |

Selected (validation only): **ridge**. 'ridge' has the best validation rmse (0.8797 vs baseline 1.201)
Registry: challenger 0.8797 does not beat registered model 0.8796 by 5%; version: None

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.795 | 1.201 |
| 3 | 0.875 | 1.201 |
| 6 | 0.883 | 1.201 |
| 12 | 0.885 | 1.201 |
| 18 | 0.886 | 1.201 |
| 24 | 0.883 | 1.201 |

## rain_probability

Status: **selected_not_registered**. 'random_forest' has the best validation brier (0.1226 vs baseline 0.2007)

Rows (complete 24 h targets): {'complete_origins': 17664, 'train': 12364, 'val': 2626, 'test': 2626, 'val_scored': 2626, 'test_scored': 2626}

Primary metric: **brier** (lower is better). Secondary metrics shown where they apply.

| Model | status | val brier | val MAE/F1 | test brier | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 0.201 | 0.388 | 0.093 | 0.177 |
| ridge | ok | 0.124 | 0.041 | 0.050 | 0.002 |
| random_forest | ok | 0.123 | 0.138 | 0.051 | 0.038 |
| sarimax | unavailable: SARIMAX is not applicable to rain_probability | | | | |
| lstm | ok | 0.129 | 0.125 | 0.055 | 0.000 |

Selected (validation only): **random_forest**. 'random_forest' has the best validation brier (0.1226 vs baseline 0.2007)
Registry: challenger 0.1226 does not beat registered model 0.122 by 5%; version: None

Per-horizon validation brier for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.101 | 0.200 |
| 3 | 0.122 | 0.200 |
| 6 | 0.123 | 0.200 |
| 12 | 0.125 | 0.201 |
| 18 | 0.124 | 0.201 |
| 24 | 0.124 | 0.202 |

## humidity

Status: **selected_not_registered**. 'ridge' has the best validation rmse (8.369 vs baseline 10.7)

Rows (complete 24 h targets): {'complete_origins': 17664, 'train': 12364, 'val': 2626, 'test': 2626, 'val_scored': 2626, 'test_scored': 2626}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 10.704 | 7.667 | 7.328 | 5.307 |
| ridge | ok | 8.369 | 6.082 | 7.039 | 5.330 |
| random_forest | ok | 8.454 | 6.049 | 6.137 | 4.505 |
| sarimax | ok | 10.158 | 8.014 | 8.453 | 6.727 |
| lstm | ok | 8.999 | 6.457 | 7.549 | 5.743 |

Selected (validation only): **ridge**. 'ridge' has the best validation rmse (8.369 vs baseline 10.7)
Registry: challenger 8.369 does not beat registered model 8.372 by 5%; version: None

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 3.860 | 10.701 |
| 3 | 6.451 | 10.701 |
| 6 | 7.605 | 10.705 |
| 12 | 8.524 | 10.702 |
| 18 | 9.206 | 10.705 |
| 24 | 9.789 | 10.708 |

## uv_index

Status: **insufficient_data**. only 68 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 98, 'train': 68, 'val': 0, 'test': 0}

## wind_speed

Status: **selected_not_registered**. 'random_forest' has the best validation rmse (0.8757 vs baseline 1.161)

Rows (complete 24 h targets): {'complete_origins': 17664, 'train': 12364, 'val': 2626, 'test': 2626, 'val_scored': 2626, 'test_scored': 2626}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 1.161 | 0.876 | 0.868 | 0.632 |
| ridge | ok | 0.880 | 0.680 | 0.641 | 0.484 |
| random_forest | ok | 0.876 | 0.675 | 0.654 | 0.495 |
| sarimax | ok | 0.920 | 0.694 | 0.693 | 0.535 |
| lstm | ok | 0.901 | 0.688 | 0.663 | 0.500 |

Selected (validation only): **random_forest**. 'random_forest' has the best validation rmse (0.8757 vs baseline 1.161)
Registry: challenger 0.8757 does not beat registered model 0.8766 by 5%; version: None

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 0.671 | 1.162 |
| 3 | 0.799 | 1.162 |
| 6 | 0.857 | 1.162 |
| 12 | 0.897 | 1.161 |
| 18 | 0.910 | 1.161 |
| 24 | 0.912 | 1.160 |

## wind_direction

Status: **selected_not_registered**. 'ridge' has the best validation circ_mae (50.93 vs baseline 60.54)

Rows (complete 24 h targets): {'complete_origins': 17664, 'train': 12364, 'val': 2626, 'test': 2626, 'val_scored': 2626, 'test_scored': 2626}

Primary metric: **circ_mae** (lower is better). Secondary metrics shown where they apply.

| Model | status | val circ_mae | val MAE/F1 | test circ_mae | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 60.539 | 76.983 | 61.082 | 78.494 |
| ridge | ok | 50.929 | 67.734 | 52.261 | 70.366 |
| random_forest | ok | 59.001 | 76.846 | 56.084 | 73.701 |
| sarimax | unavailable: SARIMAX is not applicable to wind_direction | | | | |
| lstm | ok | 55.423 | 72.099 | 61.728 | 76.774 |

Selected (validation only): **ridge**. 'ridge' has the best validation circ_mae (50.93 vs baseline 60.54)
Registry: challenger 50.93 does not beat registered model 50.94 by 5%; version: None

Per-horizon validation circ_mae for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 26.736 | 60.557 |
| 3 | 43.466 | 60.575 |
| 6 | 50.985 | 60.563 |
| 12 | 53.521 | 60.527 |
| 18 | 54.028 | 60.557 |
| 24 | 55.156 | 60.539 |
