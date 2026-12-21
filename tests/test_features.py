import numpy as np
import pandas as pd
import pytest

from agentweather.config.settings import ForecastConfig
from agentweather.features.builder import build_features
from agentweather.features.time_features import add_time_features, add_wind_components
from phase2_helpers import hourly_frame, hourly_index

CFG = ForecastConfig()


def test_time_features_use_karachi_clock():
    idx = pd.DatetimeIndex(["2026-01-01 19:00"], tz="UTC")       # 00:00 on 2 Jan in Lahore (UTC+5)
    out = add_time_features(pd.DataFrame(index=idx))
    assert out.loc[idx[0], ["hour", "day_of_month", "day_of_week", "month"]].tolist() == [0, 2, 4, 1]
    assert out["is_weekend"].iloc[0] == 0


def test_weekend_and_cyclical_encoding():
    idx = pd.DatetimeIndex(["2026-01-03 07:00", "2026-01-03 19:00"], tz="UTC")   # Sat 12:00 and Sun 00:00 local
    out = add_time_features(pd.DataFrame(index=idx))
    assert out["is_weekend"].tolist() == [1, 1]
    assert out["hour_sin"].iloc[1] == pytest.approx(0.0, abs=1e-9) and out["hour_cos"].iloc[1] == pytest.approx(1.0)
    assert np.allclose(out["hour_sin"] ** 2 + out["hour_cos"] ** 2, 1) and np.allclose(out["month_sin"] ** 2 + out["month_cos"] ** 2, 1)


def test_wind_direction_sine_cosine():
    out = add_wind_components(pd.DataFrame({"wind_deg": [0, 90, 180, 270, np.nan]}))
    assert out["wind_dir_sin"].round(6).tolist()[:4] == [0.0, 1.0, 0.0, -1.0]
    assert np.allclose(out["wind_dir_cos"].iloc[:4], [1.0, 0.0, -1.0, 0.0], atol=1e-9)
    assert np.isnan(out["wind_dir_sin"].iloc[4])
    assert abs(add_wind_components(pd.DataFrame({"wind_deg": [359.0]}))["wind_dir_sin"].iloc[0]) < 0.02


def test_lag_rolling_and_rate_of_change_values():
    weather, air = build_features(hourly_frame(60), CFG, "Lahore")
    pm = air["pm25"]
    assert air["pm25_lag_1h"].iloc[30] == pm.iloc[29] and air["pm25_lag_24h"].iloc[30] == pm.iloc[6]
    assert air["pm25_lag_24h"].iloc[:24].isna().all()
    assert air["pm25_roll_mean_3h"].iloc[10] == pytest.approx(pm.iloc[8:11].mean())
    assert air["pm25_roll_min_6h"].iloc[20] == pm.iloc[15:21].min()
    assert air["pm25_roll_max_24h"].iloc[40] == pm.iloc[17:41].max()
    assert air["pm25_roc_3h"].iloc[10] == pm.iloc[10] - pm.iloc[7]


def test_expected_columns_exist_in_the_right_groups():
    weather, air = build_features(hourly_frame(60), CFG, "Lahore")
    for col in ["temperature_c", "humidity_pct", "precipitation_mm", "uv_index", "wind_speed_ms",
                "wind_dir_sin", "wind_dir_cos", "hour_sin", "month_cos", "is_weekend", "temperature_c_lag_12h"]:
        assert col in weather.columns, col
    for col in ["us_aqi", "pm25", "pm10", "no2", "o3", "so2", "co", "us_aqi_lag_6h", "co_roll_mean_12h"]:
        assert col in air.columns, col
    assert not set(weather.columns) & set(c for c in air.columns if c not in ("city", "timestamp_pkt"))
    assert (weather["city"] == "Lahore").all()


def test_feature_names_follow_hopsworks_rules():
    import re
    weather, air = build_features(hourly_frame(60), CFG, "Lahore")
    for c in [*weather.columns, *air.columns]:
        assert re.match(r"^[a-z][a-z0-9_]{0,62}$", c), c


def test_raw_degrees_are_not_lagged():
    weather, _ = build_features(hourly_frame(60), CFG, "Lahore")
    assert not any(c.startswith("wind_deg_") for c in weather.columns)
