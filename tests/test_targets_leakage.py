import numpy as np
import pandas as pd
import pytest

from agentweather.config.settings import ForecastConfig
from agentweather.features.builder import build_features
from agentweather.features.targets import add_rain_event, build_targets
from phase2_helpers import hourly_frame

CFG = ForecastConfig()


def test_targets_are_values_k_hours_ahead():
    f = hourly_frame(60)
    t = build_targets(f, CFG.metrics, 24, 0.1, "Lahore")
    assert t["target_aqi_h1"].iloc[10] == f["us_aqi"].iloc[11]
    assert t["target_aqi_h24"].iloc[10] == f["us_aqi"].iloc[34]
    assert t["target_temperature_h6"].iloc[0] == f["temperature_c"].iloc[6]
    assert t["target_wind_direction_h3"].iloc[5] == f["wind_deg"].iloc[8]


def test_all_metrics_and_horizons_present():
    t = build_targets(hourly_frame(60), CFG.metrics, 24, 0.1, "Lahore")
    for m in CFG.metrics:
        assert all(f"target_{m}_h{k}" in t.columns for k in range(1, 25))
        assert f"target_{m}_n_horizons" in t.columns


def test_rows_without_a_full_future_are_kept_with_missing_targets():
    f = hourly_frame(60)
    t = build_targets(f, CFG.metrics, 24, 0.1, "Lahore")
    assert len(t) == len(f)                                   # newest rows kept for forecasting
    assert t["target_aqi_h24"].iloc[-24:].isna().all()
    assert t["target_aqi_h24"].iloc[-25] == f["us_aqi"].iloc[-1]
    assert t["target_aqi_n_horizons"].iloc[-1] == 0 and t["target_aqi_n_horizons"].iloc[0] == 24
    assert t["target_aqi_h1"].iloc[-1] != t["target_aqi_h1"].iloc[-1]   # NaN


def test_rain_event_unknown_precip_is_missing_not_dry():
    df = pd.DataFrame({"precipitation_mm": [0.0, 0.05, 0.1, 3.0, np.nan]})
    assert add_rain_event(df, 0.1).tolist()[:4] == [0.0, 0.0, 1.0, 1.0]
    assert np.isnan(add_rain_event(df, 0.1).iloc[4])


def test_unknown_metric_is_rejected():
    with pytest.raises(KeyError):
        build_targets(hourly_frame(30), ["not_a_metric"], 24)


def test_changing_the_future_never_changes_past_features():
    """Leakage guard: perturb everything AFTER row t; features at rows <= t must not move."""
    f = hourly_frame(120)
    t = 70
    w1, a1 = build_features(f, CFG, "Lahore")
    g = f.copy()
    numeric = g.select_dtypes("number").columns
    g.iloc[t + 1:, [g.columns.get_loc(c) for c in numeric]] = 99999.0
    w2, a2 = build_features(g, CFG, "Lahore")
    for before, after in ((w1, w2), (a1, a2)):
        num = before.select_dtypes("number").columns
        pd.testing.assert_frame_equal(before.iloc[: t + 1][num], after.iloc[: t + 1][num])


def test_targets_do_change_with_the_future():
    f = hourly_frame(120)
    g = f.copy(); g.loc[g.index[100], "us_aqi"] = 12345.0
    assert build_targets(g, CFG.metrics, 24)["target_aqi_h5"].iloc[95] == 12345.0
    assert build_targets(f, CFG.metrics, 24)["target_aqi_h5"].iloc[95] != 12345.0
