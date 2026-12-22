# Model Comparison Report

Source: `python -m agentweather.pipelines.training_pipeline` run on the repository's real data (CSV backend, local
model registry). Every number comes from that run; nothing is estimated. SARIMAX and LSTM could **not** be run in the
environment that produced this report (the `statsmodels` and `torch` packages are not installed there), so they appear
as `unavailable`. Run the same command on a machine with `requirements-ml.txt` installed to fill those rows.

## Read this before trusting any number

- **Tiny evaluation windows.** Only AQI had enough data. Validation and test each contain **52 forecast origins
  (about 2 days)**, drawn from a 3-week history (22 Nov to 14 Dec 2026). Differences between models are within what
  chance could produce, and the test period is a different air-pollution regime from validation (the baseline's RMSE
  jumps from 71 to 111).
- **The AQI winner is a weak winner.** Ridge beat the 24 h-ago baseline on validation RMSE (69.2 vs 71.0) but is
  *worse* on validation MAE (60.9 vs 49.5), has a negative validation R² (-1.18), and is worse than the baseline at
  horizons of 12 h and longer on validation. It is clearly better at the first 6 hours (for example 25.9 vs 72.0 at +1 h).
  On the test period it beat the baseline at every horizon shown (76.2 vs 110.7 overall RMSE), but the test set was not
  used for selection and is as small as validation.
- **The selected ridge uses strong shrinkage** (alpha 1000 chosen from a grid of 0.1 to 10000), a sign that the data are too few for flexible models.
- **Random forest** lost to the baseline on validation (84.8 vs 71.0) and was not selected.
- **Weather metrics, UV and rain** have no complete training windows yet (see `insufficient_data` below), so no model
  exists for them and the forecast service reports them as unavailable. They need the Open-Meteo hourly backfill.
- US AQI comes from PM2.5 only (the OpenAQ station reports no other pollutant), so it is a lower bound of the true AQI.

## Results
Generated (UTC): 2026-12-15T14:59:21.235100+00:00. Every number below was measured by `python -m agentweather.pipelines.training_pipeline`; nothing is estimated or copied from elsewhere.

## aqi

Status: **selected**. 'ridge' has the best validation rmse (69.23 vs baseline 71.04)

Rows (complete 24 h targets): {'complete_origins': 506, 'train': 354, 'val': 52, 'test': 52, 'val_scored': 52, 'test_scored': 52}

Primary metric: **rmse** (lower is better). Secondary metrics shown where they apply.

| Model | status | val rmse | val MAE/F1 | test rmse | test MAE/F1 |
|---|---|---|---|---|---|
| baseline (same hour yesterday) | ok | 71.041 | 49.547 | 110.708 | 97.163 |
| ridge | ok | 69.235 | 60.916 | 76.217 | 65.899 |
| random_forest | ok | 84.781 | 69.237 | 83.730 | 72.802 |
| sarimax | unavailable: statsmodels is not installed (pip install statsmodels) | | | | |
| lstm | unavailable: torch is not installed (pip install torch) | | | | |

Selected (validation only): **ridge**. 'ridge' has the best validation rmse (69.23 vs baseline 71.04)
Registry: no usable registered model to compare against; version: 1

Per-horizon validation rmse for the selected model vs baseline:

| Horizon (h) | model | baseline |
|---|---|---|
| 1 | 25.926 | 72.011 |
| 3 | 46.840 | 72.041 |
| 6 | 70.916 | 72.144 |
| 12 | 75.372 | 70.507 |
| 18 | 72.310 | 70.228 |
| 24 | 71.759 | 70.900 |

## temperature

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## precipitation

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## rain_probability

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## humidity

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## uv_index

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## wind_speed

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}

## wind_direction

Status: **insufficient_data**. only 0 training rows (need 168)

Rows (complete 24 h targets): {'complete_origins': 0, 'train': 0, 'val': 0, 'test': 0}
