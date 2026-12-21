import numpy as np
import pandas as pd

from agentweather.cleaning.align import add_local_time, combine_by_priority, to_hourly_grid
from agentweather.cleaning.impute import impute_short_gaps
from agentweather.cleaning.outliers import flag_outliers
from agentweather.cleaning.pipeline import CleaningReport, build_hourly_frame, clean_air, clean_weather
from agentweather.cleaning.standardize import standardize_air, standardize_column_names, standardize_weather
from agentweather.cleaning.validate import validate_ranges
from agentweather.config.settings import CleaningConfig, ForecastConfig
from phase2_helpers import hourly_index, raw_air, raw_weather


def test_column_names_are_standardized():
    df = standardize_column_names(pd.DataFrame({" Temp C ": [1], "Wind-Speed": [2]}))
    assert list(df.columns) == ["temp_c", "wind_speed"]


def test_weather_timestamps_floor_to_hour_and_duplicates_removed():
    df = raw_weather(3)
    df.loc[1, "timestamp_utc"] = "2026-01-01T00:35:00Z"      # same hour as row 0
    df.loc[1, "ingested_at_utc"] = "2026-01-11T00:00:00Z"    # newer ingestion
    df.loc[1, "temperature_c"] = 99.0
    out, rep = standardize_weather(df, "openweather")
    assert rep["duplicates_removed"] == 1
    assert out["timestamp_utc"].dt.minute.eq(0).all()
    assert out.loc[out.timestamp_utc == pd.Timestamp("2026-01-01 00:00", tz="UTC"), "temperature_c"].iloc[0] == 99.0


def test_invalid_timestamps_are_dropped_and_counted():
    df = raw_weather(3)
    df.loc[0, "timestamp_utc"] = "not a date"
    out, rep = standardize_weather(df, "openweather")
    assert rep["invalid_timestamps"] == 1 and len(out) == 2


def test_missing_columns_stay_nan_not_zero():
    out, _ = standardize_weather(raw_weather(3), "openweather")
    assert out["rain_probability"].isna().all() and out["uv_index"].isna().all()


def test_openweather_air_pm2_5_renamed():
    df = pd.DataFrame({"timestamp_utc": ["2026-01-01T00:00:00Z"], "pm2_5": [10.0], "ow_aqi": [3]})
    out, _ = standardize_air(df, "openweather")
    assert out.loc[0, "pm25"] == 10.0 and "ow_aqi" not in out.columns


def test_validate_sets_impossible_to_nan_but_keeps_real_extremes():
    df = pd.DataFrame({"pm25": [500.0, 5000.0, 10.0], "humidity_pct": [100.0, 120.0, 50.0],
                       "precipitation_mm": [180.0, -1.0, 0.0]})
    out, invalid = validate_ranges(df)
    assert out["pm25"].tolist()[0] == 500.0 and np.isnan(out["pm25"][1])
    assert np.isnan(out["humidity_pct"][1]) and out["precipitation_mm"][0] == 180.0
    assert invalid == {"pm25": 1, "humidity_pct": 1, "precipitation_mm": 1}


def test_impute_fills_short_gap_only_between_real_values():
    idx = hourly_index(10)
    df = pd.DataFrame({"temperature_c": [1, 2, np.nan, np.nan, 5, 6, np.nan, np.nan, np.nan, np.nan]}, index=idx, dtype=float)
    out, filled = impute_short_gaps(df, max_gap_hours=3)
    assert out["temperature_c"].iloc[2:4].tolist() == [3.0, 4.0]
    assert out["temperature_c"].iloc[6:].isna().all()          # trailing gap: never extrapolated
    assert filled == {"temperature_c": 2} and out["n_imputed_fields"].sum() == 2


def test_impute_never_fills_long_gap_even_partially():
    idx = hourly_index(8)
    df = pd.DataFrame({"temperature_c": [1, np.nan, np.nan, np.nan, np.nan, 6, 7, 8]}, index=idx, dtype=float)
    out, _ = impute_short_gaps(df, max_gap_hours=3)
    assert out["temperature_c"].iloc[1:5].isna().all()


def test_precipitation_is_never_imputed_or_zero_filled():
    idx = hourly_index(5)
    df = pd.DataFrame({"precipitation_mm": [1.0, np.nan, 2.0, np.nan, np.nan]}, index=idx)
    out, _ = impute_short_gaps(df)
    assert out["precipitation_mm"].isna().tolist() == [False, True, False, True, True]


def test_outliers_are_flagged_not_removed():
    idx = hourly_index(80)
    values = np.full(80, 50.0) + np.random.default_rng(0).normal(0, 1, 80)
    values[60] = 900.0
    out, counts = flag_outliers(pd.DataFrame({"pm25": values}, index=idx), ["pm25"])
    assert out["pm25"].iloc[60] == 900.0 and out["n_outlier_flags"].iloc[60] == 1
    assert counts["pm25"] >= 1


def test_hourly_grid_inserts_missing_hours_and_pkt_offset():
    std, _ = standardize_weather(raw_weather(4, step_hours=3), "openweather")
    grid = to_hourly_grid(std)
    assert len(grid) == 10 and grid["temperature_c"].notna().sum() == 4
    local = add_local_time(grid)
    assert local["timestamp_pkt"].iloc[0] == "2026-01-01T05:00:00+05:00"


def test_combine_by_priority_does_not_mix_sources_unless_asked():
    a = pd.DataFrame({"x": [1.0, np.nan], "source": "A"}, index=hourly_index(2))
    b = pd.DataFrame({"x": [9.0, 9.0], "source": "B"}, index=hourly_index(2))
    assert combine_by_priority([("A", a), ("B", b)], fallback=False)["source"].eq("A").all()
    mixed = combine_by_priority([("A", a), ("B", b)], fallback=True)
    assert mixed["source"].tolist() == ["A", "B"]


def test_weather_and_air_align_on_the_same_utc_hours():
    raw = {"openweather_weather": raw_weather(48), "openaq_air": raw_air(48)}
    frame, report = build_hourly_frame(raw, CleaningConfig(), ForecastConfig())
    assert frame.index.tz is not None and str(frame.index.tz) == "UTC"
    assert frame["temperature_c"].notna().all() and frame["pm25"].notna().all()
    assert frame["us_aqi"].notna().sum() > 0
    assert frame["timestamp_pkt"].iloc[0].endswith("+05:00")


def test_empty_sources_are_reported_not_hidden():
    report = CleaningReport()
    assert clean_air({}, CleaningConfig(), report).empty
    assert any("no data" in n for n in report.notes)
