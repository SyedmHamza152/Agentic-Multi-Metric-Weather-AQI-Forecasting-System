# Forecasting Methodology

## Problem
At every hour t, forecast eight quantities for t+1 ... t+24 for Lahore: US AQI, temperature, precipitation, rain
probability, humidity, UV index, wind speed, wind direction. Time is stored in UTC; forecasts also carry Asia/Karachi
(UTC+5) timestamps.

## Multi-horizon strategy: direct, one model per metric and family
Each model receives the features at time t and outputs all 24 horizons at once (Ridge and Random Forest are natively
multi-output, the LSTM has 24 outputs). The alternative, recursive forecasting (predict t+1, feed it back), accumulates
error and needs future inputs that do not exist, so it is not used. SARIMAX is the exception: it forecasts 24 steps
ahead from its own state, which is how the model is defined.

## Targets
`target_<metric>_h<k>` from Phase 2. Rain probability is learned from the event "precipitation >= 0.1 mm" and
the model outputs a probability (clipped to 0-1, shown as %). Wind direction is learned as sin and cos of the angle
and rebuilt with atan2, so 359 and 1 degrees are neighbours; its errors are circular.

## Data splitting (never random)
Rows with all 24 future values known are split by time: first 70 % train, next 15 % validation, last 15 % test, with a
24-hour gap before validation and before test. The gap matters because a training row's labels reach 24 h into the
future; without it the end of training and the start of validation would describe the same hours. Hyper-parameters are
tuned with expanding-window walk-forward folds inside the training period only. The scalers, imputers and (for the LSTM)
the early-stopping holdout are fitted on training data only. The newest 24 hours have no full targets and are never
used for training or scoring; they are the rows we forecast from.

## Models
| Family | Input | Notes |
|---|---|---|
| Baseline | observation 24 h before the target hour | the benchmark every model must beat |
| SARIMAX | the metric's own hourly history | order (1,0,1), seasonal (1,0,0,24) by default; not applicable to rain and wind direction; needs `statsmodels` |
| Ridge | engineered lags, rolling stats, time and wind features | median imputation + standardization in a pipeline; alpha tuned by walk-forward CV |
| Random Forest | same features | depth and leaf size tuned by walk-forward CV |
| LSTM (PyTorch) | last 24 hourly steps of the non-lagged features | dropout, weight decay, gradient clipping, early stopping on the last 15 % of training; needs `torch` |

Features that are empty in more than half of the training rows are dropped instead of guessed. At forecast time a row
with fewer than 30 % of its features available gets no forecast.

## Evaluation
Regression: RMSE, MAE, R². Rain probability: Brier score (primary), precision, recall, F1 (threshold 0.5), ROC-AUC
when both outcomes occur. Wind direction: circular MAE and RMSE. Every metric is reported overall and for each of the 24
horizons, on validation and on test. All models and the baseline are scored on exactly the same origins.

## Selection and replacement
1. Rank families by validation primary metric (RMSE, Brier, circular MAE). Test scores are never used to choose.
2. The winner must beat the baseline on validation (margin `baseline_margin`, default 0). Otherwise no model is selected
   and the metric stays unavailable; the baseline is never silently substituted.
3. A registered model is replaced only if the new model beats it by `replace_margin` (default 5 %), with both scored on the
   same new validation window.
No assumption is made that the LSTM wins.

## Registry and serving
The winner is saved with its feature columns and schema, horizons, validation metrics (including the baseline's), training
configuration, data window and timestamp, in the local registry or the Hopsworks Model Registry. `ForecastService`
loads the latest registered version per metric, builds the 24 hourly predictions from the newest feature row,
validates ranges (clipping and counting out-of-range values), records model name, version, family and issue time, and
stores them in the `forecast_predictions` feature group (or CSV). It refuses to forecast from features older than
`max_feature_age_hours` (3 h) and reports metrics without a model as unavailable.

## Explainability
Ridge: exact linear attributions (equal to SHAP for a linear model). Random forest: SHAP TreeExplainer if `shap` is
installed, otherwise global impurity importance only. LSTM, SARIMAX and wind direction: reported as unsupported.

## Limitations
- ~2 years of hourly data (Dec 2024 – Dec 2026). Seasonality beyond the daily cycle is only weakly covered; winter
  smog episodes dominate AQI and the test window is a single season.
- UV index cannot be trained yet: Open-Meteo history has almost no UV coverage (68 complete rows, need 168).
- Missing inputs inside LSTM windows are replaced by training medians.
- The deployed model is fitted on the training period only (not refitted on train+validation).
- LSTM trains on GPU when `torch.cuda.is_available()` (torch 2.11.0+cu128 verified on RTX A1000); otherwise CPU.
