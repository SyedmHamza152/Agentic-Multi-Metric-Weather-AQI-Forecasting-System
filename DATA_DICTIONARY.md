# Data Dictionary

All timestamps: `timestamp_utc` is the canonical UTC hour (storage key). `timestamp_pkt` is the same instant as text in Asia/Karachi (UTC+05:00, no DST) for display. Calendar features use the Karachi clock.

## Units
| Quantity | Unit |
|---|---|
| temperature | °C |
| humidity, cloud, rain probability | % |
| wind speed | m/s |
| wind direction | degrees (0–360, direction wind comes from); also `wind_dir_sin/cos` |
| precipitation | mm per hour |
| pressure | hPa |
| PM2.5, PM10, NO2, O3, SO2, CO | µg/m³ |
| AQI | US EPA AQI, 0–500 |

## Cleaned hourly frame (basis of all processed groups)
| Column | Meaning |
|---|---|
| temperature_c, humidity_pct, wind_speed_ms, wind_deg, precipitation_mm, rain_probability, uv_index, pressure_hpa, cloud_pct | Weather observations (missing stays missing) |
| pm25, pm10, no2, o3, so2, co | Pollutant concentrations, µg/m³; several stations are combined by hourly median |
| aqi_sub_<pollutant> | EPA sub-index for each pollutant |
| us_aqi | Overall **locally calculated** US EPA AQI: highest sub-index; PM uses NowCast, O3/CO 8 h mean, NO2/SO2 1 h |
| us_aqi_dominant | Pollutant that set `us_aqi` |
| us_aqi_n_pollutants | How many pollutants had valid data. 1 means PM only, so the AQI is a lower bound |
| us_aqi_24h_avg | US AQI with plain 24 h PM averages (the regulatory daily style) for comparison |
| us_aqi_method | Text describing the calculation |
| weather_source / air_source | Provider that supplied the row (openmeteo, openweather, openaq) |
| n_stations | Air-quality stations combined for that hour |
| weather_/air_n_imputed_fields | How many values in that row were interpolated (short gaps only) |
| weather_/air_n_outlier_flags | Statistical outlier flags (informational; values are never removed) |

## Time features (in cleaned_weather_features)
hour, day_of_week (Mon=0), day_of_month, month, is_weekend (Sat/Sun, configurable), hour_sin/hour_cos, month_sin/month_cos.

## Derived feature naming
For each base column `x`:

| Pattern | Meaning |
|---|---|
| `x_lag_{1,3,6,12,24}h` | Value k hours earlier |
| `x_roll_mean_{3,6,12,24}h` | Trailing mean over the last k hours (including now) |
| `x_roll_min_/roll_max_{6,24}h` | Trailing minimum / maximum |
| `x_roc_{1,3}h` | x(t) − x(t−k) |

Base columns: weather = temperature_c, humidity_pct, precipitation_mm, rain_probability, uv_index, wind_speed_ms, wind_dir_sin, wind_dir_cos, pressure_hpa, cloud_pct. Air = us_aqi, pm25, pm10, no2, o3, so2, co. Raw `wind_deg` is stored but not lagged (it is circular).

## Targets (forecast_training_targets)
`target_<metric>_h<k>` = value of the metric k hours after the row's time, k = 1..24; `target_<metric>_n_horizons` = how many of the 24 are known.

| metric | Source column |
|---|---|
| aqi | us_aqi |
| temperature | temperature_c |
| precipitation | precipitation_mm |
| rain_probability | rain_occurred = 1 if precipitation ≥ 0.1 mm, 0 if not, missing if unknown (a model predicts its probability; this is a proxy, not a provider's forecast probability) |
| humidity | humidity_pct |
| uv_index | uv_index |
| wind_speed | wind_speed_ms |
| wind_direction | wind_deg (evaluate with circular error in Phase 3) |

## Current column counts (real data, generated)
| Group | Columns |
|---|---|
| cleaned_weather_features | 176 |
| cleaned_air_quality_features | 129 |
| forecast_training_targets | 203 |

Full column lists: see `data/processed/*.csv` headers after running `python -m agentweather.pipelines.feature_pipeline`.

## Data coverage warning (measured on the current CSVs)
- Weather: 41 of 531 hourly slots have a temperature (OpenWeather snapshots are ~8 h apart). Hourly weather history needs `--include-openmeteo` or the OpenWeather timemachine.
- UV index: no values at all; rain_probability: none from OpenWeather.
- US AQI available for 529 hours (PM2.5 only; OpenAQ reports no other pollutants for this station).
