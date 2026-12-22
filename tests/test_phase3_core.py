import numpy as np
import pandas as pd
import pytest

from agentweather.models.baseline import baseline_predict
from agentweather.models.codecs import CircularCodec, ProbabilityCodec, get_codec
from agentweather.models.data import complete_origins, feature_columns, observed_series, target_matrix
from agentweather.models.metrics import (circular_error_deg, evaluate, primary_metric_name, probability_metrics,
                                         regression_metrics)
from agentweather.models.selection import beats, select_best, should_replace
from agentweather.models.splits import chronological_split, walk_forward_folds
from phase3_helpers import synthetic_table


# ---------------- splits ----------------
def test_split_is_chronological_with_gaps_and_no_overlap():
    idx = pd.date_range("2026-01-01", periods=500, freq="h", tz="UTC")
    s = chronological_split(idx, 0.7, 0.15, 24)
    assert s.train.max() < s.val.min() < s.val.max() < s.test.min()
    assert s.val.min() - s.train.max() > pd.Timedelta(hours=24)       # purge gap
    assert s.test.min() - s.val.max() > pd.Timedelta(hours=24)
    assert not set(s.train) & set(s.val) and not set(s.val) & set(s.test)
    assert s.sizes()["train"] == 350


def test_split_labels_of_train_never_reach_validation_period():
    idx = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
    s = chronological_split(idx, 0.7, 0.15, 24)
    assert s.train.max() + pd.Timedelta(hours=24) < s.val.min()       # last train label hour precedes first val origin


def test_split_rejects_bad_fractions_and_handles_tiny_input():
    idx = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    with pytest.raises(ValueError):
        chronological_split(idx, 0.9, 0.2, 24)
    assert chronological_split(idx[:2], 0.7, 0.15, 24).sizes() == {"train": 0, "val": 0, "test": 0}


def test_walk_forward_folds_expand_and_never_look_ahead():
    idx = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
    folds = list(walk_forward_folds(idx, 3, 24))
    assert len(folds) >= 2
    sizes = [len(tr) for tr, _ in folds]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    for tr, va in folds:
        assert tr.max() + pd.Timedelta(hours=24) < va.min()


# ---------------- metrics ----------------
def test_regression_metrics_known_values_and_nan_handling():
    y = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]]); p = np.array([[2.0, 2.0, 9.0], [3.0, 6.0, np.nan]])
    m = regression_metrics(y, p)
    assert m["n"] == 4 and m["mae"] == pytest.approx((1 + 0 + 0 + 2) / 4) and m["rmse"] == pytest.approx(np.sqrt((1 + 4) / 4))
    assert regression_metrics(np.array([1.0, 1.0]), np.array([1.0, 1.0]))["r2"] is None     # constant truth: R2 undefined
    assert regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))["r2"] == pytest.approx(1.0)


def test_circular_error_wraps_around():
    assert circular_error_deg(np.array([359.0, 10.0, 0.0]), np.array([1.0, 350.0, 180.0])).tolist() == [2.0, 20.0, 180.0]
    out = evaluate("wind_direction", np.array([[359.0]]), np.array([[1.0]]))
    assert out["overall"]["circ_mae"] == pytest.approx(2.0)


def test_probability_metrics_known_values():
    y = np.array([1, 1, 0, 0, 1.0]); p = np.array([0.9, 0.4, 0.2, 0.6, 0.8])
    m = probability_metrics(y, p, 0.5)
    assert m["brier"] == pytest.approx(((0.1) ** 2 + 0.6 ** 2 + 0.2 ** 2 + 0.6 ** 2 + 0.2 ** 2) / 5)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == pytest.approx(5 / 6)
    assert probability_metrics(np.zeros(5), np.full(5, 0.1))["roc_auc"] is None         # one class: AUC undefined


def test_per_horizon_report_shape_and_primary_names():
    y = np.random.default_rng(0).random((10, 24)); out = evaluate("aqi", y, y + 0.1)
    assert len(out["per_horizon"]) == 24 and out["per_horizon"][0]["horizon"] == 1
    assert out["overall"]["rmse"] == pytest.approx(0.1)
    assert (primary_metric_name("aqi"), primary_metric_name("rain_probability"), primary_metric_name("wind_direction")) == ("rmse", "brier", "circ_mae")


# ---------------- codecs ----------------
def test_circular_codec_round_trip_and_probability_clip():
    deg = np.array([[0.0, 90.0, 359.0, 180.0]])
    assert np.allclose(CircularCodec().decode(CircularCodec().encode(deg)), deg % 360, atol=1e-6)
    assert ProbabilityCodec().decode(np.array([[-0.2, 0.5, 1.4]])).tolist() == [[0.0, 0.5, 1.0]]
    assert get_codec("wind_direction").n_components == 2


# ---------------- data and baseline ----------------
def test_observed_series_reconstructs_the_metric():
    t = synthetic_table(80)
    obs = observed_series(t, "aqi")
    assert np.allclose(obs.iloc[1:].to_numpy(), t["us_aqi"].iloc[1:].to_numpy())


def test_complete_origins_exclude_the_newest_24_hours():
    t = synthetic_table(100)
    o = complete_origins(t, "aqi")
    assert len(o) == 100 - 24 and o.max() == t.index[-25]


def test_baseline_is_value_from_same_hour_yesterday_and_available_at_forecast_time():
    t = synthetic_table(120)
    origin = t.index[60]
    pred = baseline_predict(t, "aqi", pd.DatetimeIndex([origin]))[0]
    for h in range(1, 25):
        assert pred[h - 1] == t["us_aqi"].iloc[60 + h - 24]            # obs(t+h-24)
    assert t.index[60 + 24 - 24] <= origin                              # newest value used is the one at the origin


def test_feature_columns_exclude_targets_and_flags():
    cols = feature_columns(synthetic_table(100))
    assert not any(c.startswith("target_") for c in cols)
    assert "pm25_lag_24h" in cols and "hour_sin" in cols
    seq = feature_columns(synthetic_table(100), sequence=True)
    assert "pm25_lag_24h" not in seq and "pm25" in seq


# ---------------- selection ----------------
def _cand(score, status="ok"):
    return {"status": status, "val": {"overall": {"rmse": score}}}


def test_selection_uses_validation_only_and_requires_beating_baseline():
    base = {"overall": {"rmse": 10.0}}
    fam, why = select_best({"ridge": _cand(8.0), "rf": _cand(9.0), "lstm": _cand(12.0)}, base, "aqi", 0.0)
    assert fam == "ridge"
    fam, why = select_best({"ridge": _cand(11.0)}, base, "aqi", 0.0)
    assert fam is None and "baseline" in why
    fam, _ = select_best({"ridge": _cand(9.5)}, base, "aqi", 0.10)       # 5 % better is not the required 10 %
    assert fam is None


def test_selection_does_not_assume_lstm_wins_and_ignores_failed_models():
    base = {"overall": {"rmse": 10.0}}
    fam, _ = select_best({"lstm": _cand(5.0, "unavailable"), "random_forest": _cand(7.0)}, base, "aqi", 0.0)
    assert fam == "random_forest"
    assert select_best({"lstm": _cand(5.0, "failed")}, base, "aqi", 0.0)[0] is None


def test_replacement_rule():
    assert should_replace(8.0, 10.0, 0.05)[0] is True
    assert should_replace(9.8, 10.0, 0.05)[0] is False
    assert should_replace(9.0, None, 0.05)[0] is True
    assert beats(None, 1.0, 0.0) is False
