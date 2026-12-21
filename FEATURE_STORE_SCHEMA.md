# Feature Store Schema (Hopsworks)

Project `Forecasting_System` on `eu-west.cloud.hopsworks.ai`. Feature group version comes from
`settings.yaml → hopsworks.feature_group_version` (currently 1). The API key is read from `HOPSWORKS_API_KEY`
only. Event time is always `timestamp_utc` (UTC). Offline storage only (`online_enabled=False`).

| Feature group | Kind | Primary key | Event time |
|---|---|---|---|
| raw_weather_observations | raw | city, source, timestamp_utc | timestamp_utc |
| raw_air_quality_observations | raw | city, source, station_id, timestamp_utc | timestamp_utc |
| cleaned_weather_features | processed | city, timestamp_utc | timestamp_utc |
| cleaned_air_quality_features | processed | city, timestamp_utc | timestamp_utc |
| forecast_training_targets | processed | city, timestamp_utc | timestamp_utc |

Raw and processed data live in separate groups and are never merged.

## Phase 1 dataset → feature group
| Phase 1 dataset | Goes to | `source` value | Notes |
|---|---|---|---|
| openweather_weather | raw_weather_observations | openweather | original `source` kept in `source_detail` |
| openmeteo_weather (new, optional) | raw_weather_observations | openmeteo | hourly past hours only |
| openweather_air | raw_air_quality_observations | openweather | `pm2_5`→`pm25`; `ow_aqi`→`ow_aqi_1to5` (a 1–5 index, **not** US AQI); `station_id`="city" |
| openaq_air | raw_air_quality_observations | openaq | `location_id`→`station_id`; Phase 1 `us_aqi`→`us_aqi_computed` |
| aqicn_air, aqicn_forecast | **not sent to Hopsworks** | – | AQICN terms: no archiving without permission. They stay in the CSV store; writing them with no fallback raises `PolicyError` |

`HopsworksStore.load("openweather_weather")` returns the original Phase 1 columns (ISO `...Z` text timestamps),
so existing code keeps working when you switch backends.

## Raw weather columns
city, source, timestamp_utc, latitude, longitude, temperature_c, humidity_pct, wind_speed_ms, wind_deg,
precipitation_mm, rain_probability, uv_index, pressure_hpa, cloud_pct, weather_description, source_detail,
ingested_at_utc.

## Raw air-quality columns
city, source, station_id, timestamp_utc, latitude, longitude, station_name, pm25, pm10, no2, o3, so2, co, no, nh3,
ow_aqi_1to5, us_aqi_computed, aqi_pollutant, source_detail, ingested_at_utc. Pollutants are µg/m³.

## Processed groups
Columns are listed in `DATA_DICTIONARY.md`. They include `timestamp_pkt` (text with +05:00) and `city`.
The raw groups have a fixed, enforced column set; the processed groups have a dynamic set that is checked
against the existing group.

## Write protocol (what `HopsworksStore.save` does, in order)
1. Translate to the canonical schema; 2. validate (keys present and non-null, timezone-aware event time,
feature names lowercase `[a-z][a-z0-9_]{0,62}`, float columns are floats, no unexpected/missing raw columns);
3. drop duplicate primary keys inside the batch (keep last); 4. compare columns with the existing group
(mismatch → `SchemaError`; change the schema by creating a new `feature_group_version`);
5. insert (Hopsworks upserts on the primary key, so re-runs do not duplicate); 6. read the keys back and raise
`StorageError` if any inserted row is missing. The returned count is the number of **new** rows.

## Failure behaviour
Login retries `max_retries` times with growing waits, then raises `HopsworksConnectionError` (messages never contain
the key). `storage.backend: csv` never imports the `hopsworks` package.

## Verification status
Logic is covered by tests that use an in-memory fake of the Hopsworks client. Real-cluster behaviour has **not**
been verified from the development sandbox (no network). Run on your machine:
`HOPSWORKS_API_KEY=... pytest -m integration tests/test_hopsworks_integration.py`.
That test uses its own feature group version (9001) so it does not touch version 1.
