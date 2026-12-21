# Phase 2 – Data Engineering & MLOps: Implementation Notes

Extends the Phase 1 repo; no Phase 1 code path or data file was removed or rewritten. Phase 1 tests still pass.

## Pipeline
```
raw CSV / Hopsworks (Phase 1 datasets)
  → cleaning (standardize → validate → align → impute short gaps → flag outliers)
  → US EPA AQI (NowCast for PM)            → hourly UTC frame (+ timestamp_pkt)
  → features (time, lag, rolling, change, wind sin/cos)  → cleaned_weather_features / cleaned_air_quality_features
  → targets (t+1…t+24)                                   → forecast_training_targets
  → data/processed/*.csv (always)  +  Hopsworks feature groups (when storage.backend = hopsworks)
```
Run: `python -m agentweather.pipelines.feature_pipeline` (`--dry-run` writes nothing).

## Decisions
- **Time**: stored and joined in UTC; `timestamp_pkt` (Asia/Karachi, +05:00) is added as text for display; calendar features use the Karachi clock. Snapshots are floored to the hour (20:35 → 20:00).
- **Imputation** (`cleaning/impute.py`, `IMPUTATION_POLICY`): linear interpolation only for continuous variables, only for gaps ≤ 3 h with real values on both sides, never extrapolated. Precipitation, rain probability, UV and wind direction are never imputed and never zero-filled. Every filled value is counted in `n_imputed_fields`.
- **Out-of-range** values become missing (physical limits only); real extremes (PM2.5 500 µg/m³, 180 mm rain) are kept. Statistical outliers are only flagged, using a trailing robust z-score.
- **Sources are not mixed silently**: the first source in `cleaning.*_source_priority` with data is used; falling back to the next source hour by hour is opt-in. Several air stations are combined by hourly median.
- **US AQI** (`features/nowcast.py`, `aqi_calc.py`, existing `us_aqi.py` reused): breakpoints and truncation per EPA; PM2.5/PM10 via NowCast (12 h, needs 2 of the last 3 hours), O3/CO 8 h mean (75 % complete), NO2/SO2 1 h; overall = highest sub-index; method recorded in `us_aqi_method`. O3 NowCast is **not** implemented (8 h mean used). AQICN's own AQI and OpenWeather's 1–5 index are kept in their own columns/datasets and never enter `us_aqi`.
- **Features**: lags 1/3/6/12/24 h, trailing means 3/6/12/24 h, min/max 6/24 h, rate of change 1/3 h, cyclical hour/month, wind sin/cos. All trailing; tests prove changing the future cannot change past features.
- **Targets**: `target_<metric>_h1..24` via `shift(-k)` on a regular hourly grid; the newest rows are kept with missing targets for forecasting. Rain probability is trained on the binary event `precipitation ≥ 0.1 mm`.
- **Hopsworks**: see `FEATURE_STORE_SCHEMA.md`. CSV remains the default backend and the fallback; AQICN is routed to CSV.
- **Model registry utilities** (`registry/`): `ModelMetadata` (validated, JSON), `LocalModelRegistry` (works offline), `HopsworksModelRegistry` (register, list, best-by-validation-metric, download, verified registration). No training yet.
- **Open-Meteo** (`ingestion/openmeteo_client.py`, optional `--include-openmeteo`): added because the repo has only 41 weather snapshots. Only past hours are stored (forecast hours are dropped so they cannot leak in). Tested with mocked responses only.

## Measured on the current repo data (not synthetic)
- 531 hourly rows (22 Nov – 15 Dec). Weather: temperature known in 41 of 531 hours; UV none; rain probability none.
- US AQI available for 513 hours (PM2.5 only), range 156–467. NowCast vs plain 24 h-average AQI differ by 47 points on average, so NowCast follows rapid changes much more closely.
- Cross-check against Phase 1's `openaq_air.us_aqi` (75 rows): 52 match exactly; 23 differ by up to 18. I recomputed three of the differing hours independently from raw PM2.5 24 h means; the new values match my recomputation and the stored Phase 1 values do not, so those stored Phase 1 values look stale (likely computed from the truncated 3-day re-fetch windows). Phase 1 data was left untouched; Phase 2 does not use that column.

## Known limits
- Hourly weather history is far too thin for weather models until Open-Meteo/OpenWeather history is backfilled. This is the main risk for Phase 3.
- `aqicn_air.csv` / `aqicn_forecast.csv` are still committed in the repo by the Phase 1 workflow; the GitHub workflow should stop committing them if AQICN's terms forbid archiving.
- Hopsworks and the Open-Meteo API were not exercised against live services from the sandbox.

## Tests
`PYTHONPATH=src:tests pytest` (or `pip install -e .[dev]` then `pytest`). Integration test: `pytest -m integration` with `HOPSWORKS_API_KEY` set.
