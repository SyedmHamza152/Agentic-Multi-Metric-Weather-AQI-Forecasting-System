import numpy as np
import pandas as pd
import pytest

from agentweather.cleaning.pipeline import CleaningReport, clean_air
from agentweather.config.settings import CleaningConfig
from agentweather.features.aqi_calc import compute_us_aqi
from agentweather.features.nowcast import nowcast
from phase2_helpers import hourly_index, raw_air


def test_nowcast_of_constant_series_is_constant():
    s = pd.Series(np.full(15, 20.0), index=hourly_index(15))
    assert nowcast(s).iloc[-1] == pytest.approx(20.0)


def test_nowcast_needs_two_of_three_recent_hours():
    v = np.full(15, 20.0); v[-1] = np.nan; v[-2] = np.nan
    assert np.isnan(nowcast(pd.Series(v)).iloc[-1])
    v[-2] = 20.0
    assert nowcast(pd.Series(v)).iloc[-1] == pytest.approx(20.0)


def test_nowcast_weights_recent_hours_more_when_levels_change_fast():
    v = np.r_[np.full(11, 10.0), 100.0]
    nc = nowcast(pd.Series(v)).iloc[-1]
    # w = 10/100 -> floored at 0.5; hand calculation: (100 + 10*sum(0.5**i, i=1..11)) / (1 + sum(0.5**i))
    expected = (100 + 10 * sum(0.5 ** i for i in range(1, 12))) / (1 + sum(0.5 ** i for i in range(1, 12)))
    assert nc == pytest.approx(expected)
    assert 10 < nc < 100


def test_us_aqi_pm25_breakpoint_values():
    for pm, aqi in [(12.0, 50), (35.4, 100), (55.4, 150), (150.4, 200)]:
        out = compute_us_aqi(pd.DataFrame({"pm25": np.full(30, pm)}, index=hourly_index(30)))
        assert out["us_aqi"].iloc[-1] == aqi, pm
        assert out["us_aqi_dominant"].iloc[-1] == "pm25"
        assert out["us_aqi_24h_avg"].iloc[-1] == aqi


def test_overall_aqi_is_highest_valid_subindex_with_dominant_pollutant():
    df = pd.DataFrame({"pm25": np.full(30, 10.0), "pm10": np.full(30, 300.0)}, index=hourly_index(30))
    out = compute_us_aqi(df)
    assert out["us_aqi_dominant"].iloc[-1] == "pm10"
    assert out["us_aqi"].iloc[-1] == out["aqi_sub_pm10"].iloc[-1].round()
    assert out["us_aqi_n_pollutants"].iloc[-1] == 2


def test_insufficient_data_gives_missing_aqi_not_a_guess():
    out = compute_us_aqi(pd.DataFrame({"pm25": [np.nan, np.nan, 50.0]}, index=hourly_index(3)))
    assert out["us_aqi"].isna().all()
    out2 = compute_us_aqi(pd.DataFrame({"pm25": [np.nan] * 5}, index=hourly_index(5)))
    assert out2["us_aqi"].isna().all()


def test_method_is_recorded():
    out = compute_us_aqi(pd.DataFrame({"pm25": np.full(5, 20.0)}, index=hourly_index(5)))
    assert "NowCast" in out["us_aqi_method"].iloc[0]


def test_openweather_1_to_5_index_is_never_used_as_us_aqi():
    df = raw_air(30).rename(columns={"location_id": "location_id"})
    ow = pd.DataFrame({"timestamp_utc": raw_air(30)["timestamp_utc"], "pm2_5": 40.0, "ow_aqi": 5.0})
    out = clean_air({"openweather_air": ow}, CleaningConfig(air_source_priority=("openweather",)), CleaningReport())
    assert "ow_aqi" not in out.columns
    assert out["us_aqi"].dropna().between(100, 150).all()     # PM2.5 40 ug/m3 -> ~112, not 5
