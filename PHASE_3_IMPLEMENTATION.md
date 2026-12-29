# Phase 3 – Model Training, Selection, Forecasting & Explainability: Implementation Notes

Builds on Phase 2 (`PHASE_2_IMPLEMENTATION.md`); no Phase 1/2 code path or data file was removed. Methodology details
live in `FORECASTING_METHODOLOGY.md`; measured results in `MODEL_COMPARISON_REPORT.md` (annotated) and the
machine-generated `reports/model_comparison.md` + `reports/training_report.json`.

## Pipeline

```
data/processed/forecast_training_targets.csv  (Phase 2 output; ~17.7k hourly rows, 2 years)
  → chronological split: 70 % train / 15 % val / 15 % test, 24 h purge gap before val and test
  → per metric × per family: fit on train only → score on validation → pick winner
  → winner must beat the 24 h-ago baseline on validation, then beat the registered champion by 5 %
  → artifact + ModelMetadata saved to models/registry/<agent>/v<N>/ (local) or Hopsworks Model Registry
  → reports/model_comparison.md + reports/training_report.json
```

Run: `PYTHONPATH=src python -m agentweather.pipelines.training_pipeline`
(`--metrics aqi temperature ...`, `--families ridge ...`, `--no-register` to skip the registry).

## Model families (`src/agentweather/models/`)

All behind `ForecastModel` (`base.py`); codecs normalise targets (`codecs.py`): wind direction as sin/cos,
rain probability as the binary event `precipitation >= 0.1 mm`, everything else raw.

- **baseline** — observation from 24 h ago; the benchmark every model must beat.
- **ridge / random_forest** (`classical.py`) — direct multi-output on the engineered features; median imputation +
  scaling inside a sklearn `Pipeline`; hyper-parameters tuned with expanding-window walk-forward folds inside the
  training period only; features with <50 % coverage in train are dropped.
- **sarimax** (`statistical.py`) — univariate SARIMAX(1,0,1)×(1,0,0,24) on the metric's own hourly history;
  not applicable to rain_probability and wind_direction. Needs `statsmodels`.
- **lstm** (`lstm.py`) — PyTorch LSTM over the last 24 hourly steps → all 24 horizons at once; dropout, weight
  decay, gradient clipping, early stopping on the last 15 % of the training period (never the validation set).
  Needs `torch`; uses CUDA automatically when `torch.cuda.is_available()`.

Optional packages degrade gracefully: a missing `statsmodels`/`torch` reports the family `unavailable`, it does
not crash the run (`models/training.py`, tested in `tests/test_phase3_optional_packages.py`).

## Selection & registry

- Ranking is by the validation primary metric only (RMSE, Brier for rain, circular MAE for wind direction);
  test scores are reported but never used for selection.
- `should_replace` requires the challenger to beat the registered model by `replace_margin` (5 %) on the same new
  validation window — retraining on identical data correctly produces `selected_not_registered`.
- `registry/`: `ModelMetadata` (validated, JSON), `LocalModelRegistry` (offline), `HopsworksModelRegistry`,
  `factory.get_registry(settings)`. Artifacts are `pipeline.joblib` (sklearn) or `weights.pt` + info JSON (LSTM).
  `*.joblib`/weights are gitignored; metadata JSONs are committed.

## Forecasting (`forecasting/service.py`)

`ForecastService` loads the latest registered model per metric, builds the 24 hourly predictions from the newest
feature row, refuses stale features (> `max_feature_age_hours`, default 3 h), clips out-of-range values **and
counts them**, stamps UTC + Asia/Karachi times and model name/version/family, and writes `forecast_predictions`
(CSV or the Hopsworks feature group). Metrics without a registered model are reported `unavailable` — nothing is
invented.

## Explainability (`explain/service.py`)

Honest-by-construction: ridge gets exact linear attributions (equal to SHAP for a linear model), random forest gets
SHAP TreeExplainer when `shap` is installed (otherwise global impurity importance, labelled as such), and
sarimax/lstm/wind_direction are reported `unsupported` rather than given meaningless numbers.

## Measured results (run of 2026-12-26, torch 2.11.0+cu128 on RTX A1000)

- 7 of 8 metrics trained and selected a winner on validation; `uv_index` is `insufficient_data` (68 rows, need 168 —
  Open-Meteo history has almost no UV coverage).
- Winners: aqi→random_forest, temperature→lstm, precipitation→ridge, rain_probability→random_forest,
  humidity→ridge, wind_speed→random_forest, wind_direction→ridge. Every winner beat the 24 h-ago baseline.
- No challenger replaced the registered v1 models (all within ~0.1 % of the incumbent; the 5 % margin was not met).
- Full numbers: `reports/model_comparison.md`, `reports/training_report.json`.

## Known limits

- ~2 years of data covers only one seasonal cycle; winter-smog AQI episodes dominate.
- AQI is PM2.5-driven only (the OpenAQ station reports no other pollutant) — a lower bound of true AQI.
- LSTM missing inputs are filled with training medians (documented limitation).
- Deployed models are fitted on the training period only, not refit on train+validation.
- Hopsworks registry/serving paths are implemented but were exercised against fakes/mocks only.

## Tests

`PYTHONPATH=src:tests pytest` — Phase 3 coverage: `test_phase3_core.py`, `test_phase3_training.py`,
`test_phase3_optional_packages.py`, plus per-family and leakage tests. Integration: `pytest -m integration` with
`HOPSWORKS_API_KEY` set.
