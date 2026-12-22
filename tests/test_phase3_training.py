import json

import numpy as np
import pandas as pd
import pytest

from agentweather.config.settings import TrainingConfig, load_settings
from agentweather.forecasting import ForecastService
from agentweather.explain import ExplainService
from agentweather.models.io import create_model, load_model
from agentweather.models.reporting import render_markdown, write_report
from agentweather.models.training import registry_model_name, train_all, train_metric
from agentweather.registry import LocalModelRegistry
from agentweather.store import CSVStore
from dataclasses import replace
from phase3_helpers import synthetic_table

FAST = dict(rf_n_estimators=20, rf_max_depth=(4,), rf_min_samples_leaf=(5,), ridge_alphas=(1.0, 100.0), cv_splits=2,
            families=("ridge", "random_forest"))


@pytest.fixture(scope="module")
def table():
    return synthetic_table(700)


def settings(**kw):
    s = load_settings()
    return replace(s, training=replace(s.training, **{**FAST, **kw}))


def test_ridge_and_rf_train_and_beat_the_baseline_on_a_predictable_series(table, tmp_path):
    s = settings()
    reg = LocalModelRegistry(tmp_path / "reg")
    r = train_metric(table, "aqi", s, reg)
    assert r["status"] == "selected", r["reason"]
    assert r["selection"]["winner"] in ("ridge", "random_forest")
    assert r["registered"]["version"] == 1 and reg.get_latest(registry_model_name("aqi")).version == 1
    for fam in ("ridge", "random_forest"):
        assert r["candidates"][fam]["status"] == "ok" and len(r["candidates"][fam]["val"]["per_horizon"]) == 24
    assert r["rows"]["train"] > 300 and r["rows"]["val"] > 20


def test_split_inside_training_has_no_overlap_in_time(table):
    from agentweather.models.data import complete_origins
    from agentweather.models.splits import chronological_split
    s = settings().training
    sp = chronological_split(complete_origins(table, "aqi"), s.train_frac, s.val_frac, s.gap_hours)
    assert sp.train.max() < sp.val.min() and sp.val.max() < sp.test.min()


def test_model_never_uses_future_inputs(table):
    """Predictions at origin t must not change when everything after t is destroyed."""
    s = settings()
    from agentweather.models.data import complete_origins
    from agentweather.models.splits import chronological_split
    sp = chronological_split(complete_origins(table, "aqi"), 0.7, 0.15, 24)
    m = create_model("ridge", "aqi", s.training); m.fit(table, sp.train)
    origin = sp.val[10]
    before = m.predict(table, pd.DatetimeIndex([origin]))
    broken = table.copy()
    num = broken.select_dtypes("number").columns
    broken.loc[broken.index > origin, num] = 123456.0
    after = m.predict(broken, pd.DatetimeIndex([origin]))
    assert np.allclose(before, after)


def test_training_changes_only_with_train_rows(table):
    """Fitting must depend on training origins only: corrupting val/test rows leaves the fitted model unchanged."""
    s = settings()
    from agentweather.models.data import complete_origins
    from agentweather.models.splits import chronological_split
    sp = chronological_split(complete_origins(table, "aqi"), 0.7, 0.15, 24)
    a = create_model("ridge", "aqi", s.training); a.fit(table, sp.train)
    corrupted = table.copy()
    later = corrupted.index > sp.train.max() + pd.Timedelta(hours=24)
    corrupted.loc[later, corrupted.select_dtypes("number").columns] = np.nan
    b = create_model("ridge", "aqi", s.training); b.fit(corrupted, sp.train)
    probe = sp.train[-5:]
    assert np.allclose(a.predict(table, probe), b.predict(table, probe))


def test_insufficient_data_is_reported_not_trained(table):
    t = table.copy()
    t["target_temperature_h1"] = np.nan                     # only a few weather rows exist
    r = train_metric(t, "temperature", settings(), None)
    assert r["status"] == "insufficient_data" and r["candidates"] == {}


def test_rain_without_any_rain_is_insufficient(table):
    t = table.copy()
    for k in range(1, 25):
        t[f"target_rain_probability_h{k}"] = 0.0
    assert train_metric(t, "rain_probability", settings(), None)["status"] == "insufficient_data"


def test_rain_probability_wind_direction_and_other_metrics_train(table, tmp_path):
    s = settings(families=("ridge",))
    reg = LocalModelRegistry(tmp_path / "reg")
    out = train_all(table, s, reg, metrics=["rain_probability", "wind_direction", "temperature", "humidity"])
    for metric, r in out["results"].items():
        assert r["status"] in ("selected", "no_model_selected", "selected_not_registered"), (metric, r["reason"])
        assert r["candidates"]["ridge"]["status"] == "ok"
    rain = out["results"]["rain_probability"]["candidates"]["ridge"]["val"]["overall"]
    assert 0.0 <= rain["brier"] <= 1.0
    wd = out["results"]["wind_direction"]["candidates"]["ridge"]["val"]["overall"]
    assert 0.0 <= wd["circ_mae"] <= 180.0


def test_unavailable_families_are_reported_with_reason(table):
    r = train_metric(table, "aqi", settings(families=("ridge", "sarimax", "lstm")), None, register=False)
    for fam in ("sarimax", "lstm"):
        c = r["candidates"][fam]
        assert c["status"] in ("ok", "unavailable") and (c["status"] == "ok" or c["reason"])
    rain = train_metric(table, "rain_probability", settings(families=("sarimax",)), None)
    if rain["status"] != "insufficient_data":
        assert rain["candidates"]["sarimax"]["status"] == "unavailable" and "not applicable" in rain["candidates"]["sarimax"]["reason"]


def test_challenger_must_beat_registered_model_to_replace(table, tmp_path):
    s = settings(families=("ridge",))
    reg = LocalModelRegistry(tmp_path / "reg")
    first = train_metric(table, "aqi", s, reg)
    assert first["registered"]["version"] == 1
    second = train_metric(table, "aqi", s, reg)                     # identical challenger: not 5 % better
    assert second["registered"]["version"] is None and second["status"] == "selected_not_registered"
    assert reg.get_latest(registry_model_name("aqi")).version == 1
    third = train_metric(table, "aqi", settings(families=("ridge",), replace_margin=-1.0), reg)   # always replaces
    assert third["registered"]["version"] == 2


def test_registry_metadata_contains_what_the_agent_needs(table, tmp_path):
    reg = LocalModelRegistry(tmp_path / "reg")
    train_metric(table, "aqi", settings(families=("ridge",)), reg)
    meta = reg.get_latest("agentweather_aqi").metadata
    assert meta.horizons == list(range(1, 25)) and meta.model_family == "ridge"
    assert meta.feature_columns and meta.feature_schema and "rmse" in meta.validation_metrics
    assert "baseline_rmse" in meta.validation_metrics and meta.training_timestamp_utc
    assert meta.data_window_utc["train_end"] < meta.data_window_utc["val_start"]


def test_saved_model_reloads_with_identical_predictions(table, tmp_path):
    s = settings()
    from agentweather.models.data import complete_origins
    from agentweather.models.splits import chronological_split
    sp = chronological_split(complete_origins(table, "aqi"), 0.7, 0.15, 24)
    for fam in ("ridge", "random_forest"):
        m = create_model(fam, "aqi", s.training); m.fit(table, sp.train)
        m.save(tmp_path / fam)
        assert np.allclose(load_model(tmp_path / fam).predict(table, sp.val[:5]), m.predict(table, sp.val[:5]))


def test_forecast_service_end_to_end_24_hours(table, tmp_path):
    s = settings(families=("ridge",))
    reg = LocalModelRegistry(tmp_path / "reg")
    train_all(table, s, reg, metrics=["aqi", "temperature", "wind_direction", "rain_probability"])
    store = CSVStore(tmp_path / "fc")
    now = table.index[-1].to_pydatetime()
    res = ForecastService(s, reg, forecast_store=store).forecast(table=table, now=now)
    assert res.feature_timestamp_utc == table.index[-1]
    aqi = res.metrics["aqi"]
    assert aqi.status == "ok" and len(aqi.values) == 24 and aqi.model_version == 1 and aqi.model_family == "ridge"
    assert aqi.values[0]["forecast_timestamp_utc"] == table.index[-1] + pd.Timedelta(hours=1)
    assert aqi.values[0]["forecast_timestamp_pkt"].endswith("+05:00") and aqi.values[-1]["horizon_hours"] == 24
    assert all(0 <= v["value"] <= 500 for v in aqi.values)
    assert all(0 <= v["value"] <= 360 for v in res.metrics["wind_direction"].values)
    if res.metrics["rain_probability"].status == "ok":
        assert all(0 <= v["value"] <= 100 for v in res.metrics["rain_probability"].values)
    # metrics without a registered model are reported, not invented
    assert res.metrics["uv_index"].status == "unavailable" and res.metrics["uv_index"].values == []
    saved = store.load("forecast_predictions")
    assert len(saved) == sum(len(f.values) for f in res.metrics.values()) and saved["model_name"].notna().all()


def test_forecast_refuses_stale_features(table, tmp_path):
    s = settings(families=("ridge",))
    reg = LocalModelRegistry(tmp_path / "reg"); train_metric(table, "aqi", s, reg)
    late = (table.index[-1] + pd.Timedelta(hours=10)).to_pydatetime()
    res = ForecastService(s, reg).forecast(table=table, now=late, save=False)
    assert res.available == [] and "old" in res.metrics["aqi"].reason


def test_forecast_with_empty_registry_is_all_unavailable(table, tmp_path):
    res = ForecastService(settings(), LocalModelRegistry(tmp_path / "none")).forecast(table=table, now=table.index[-1].to_pydatetime(), save=False)
    assert res.available == [] and all("no registered model" in f.reason for f in res.metrics.values())


def test_forecast_out_of_range_values_are_clipped_and_counted(table, tmp_path):
    s = settings(families=("ridge",)); reg = LocalModelRegistry(tmp_path / "reg"); train_metric(table, "aqi", s, reg)
    t2 = table.copy(); num = t2.select_dtypes("number").columns
    t2.loc[t2.index[-1], num] = t2.loc[t2.index[-1], num] * 50        # absurd inputs push the linear model out of range
    res = ForecastService(s, reg).forecast(table=t2, now=t2.index[-1].to_pydatetime(), save=False)
    f = res.metrics["aqi"]
    if f.status == "ok":
        assert all(0 <= v["value"] <= 500 for v in f.values) and f.clipped_values > 0


def test_explain_ridge_is_exact_and_rf_is_honest(table):
    s = settings()
    from agentweather.models.data import complete_origins
    from agentweather.models.splits import chronological_split
    sp = chronological_split(complete_origins(table, "aqi"), 0.7, 0.15, 24)
    ridge = create_model("ridge", "aqi", s.training); ridge.fit(table, sp.train)
    ex = ExplainService(ridge, table)
    g = ex.global_importance(sp.val, horizon=6, top_k=5)
    assert g["supported"] and g["method"] == "linear_exact" and len(g["features"]) == 5
    assert g["features"][0]["importance"] >= g["features"][-1]["importance"]
    origin = sp.val[3]
    loc = ex.explain_forecast(origin, horizon=6, top_k=200)
    pred_space = ridge.pipe.predict(table.reindex(pd.DatetimeIndex([origin]))[ridge.feature_cols])[0, 5]
    assert loc["prediction_in_model_space"] == pytest.approx(pred_space, rel=1e-6)       # contributions add up exactly
    rf = create_model("random_forest", "aqi", s.training); rf.fit(table, sp.train)
    g2 = ExplainService(rf, table).global_importance(sp.val)
    assert g2["supported"] and g2["method"] in ("impurity_importance", "shap_tree")


def test_explain_refuses_unsupported_models_and_targets(table):
    s = settings()
    from agentweather.models.data import complete_origins
    from agentweather.models.splits import chronological_split
    sp = chronological_split(complete_origins(table, "wind_direction"), 0.7, 0.15, 24)
    m = create_model("ridge", "wind_direction", s.training); m.fit(table, sp.train)
    out = ExplainService(m, table).global_importance(sp.val)
    assert out["supported"] is False and "sin/cos" in out["reason"]


def test_reports_contain_only_measured_numbers(table, tmp_path):
    s = settings(families=("ridge",)); out = train_all(table, s, None, metrics=["aqi", "uv_index"], register=False)
    out["results"]["uv_index"]["status"]
    paths = write_report(out, tmp_path)
    data = json.loads(paths["json"].read_text())
    md = paths["markdown"].read_text()
    assert data["results"]["aqi"]["candidates"]["ridge"]["val"]["overall"]["rmse"] == pytest.approx(
        out["results"]["aqi"]["candidates"]["ridge"]["val"]["overall"]["rmse"])
    assert "## aqi" in md and "baseline" in md


def test_settings_training_defaults():
    t = load_settings().training
    assert t.gap_hours == 24 and t.train_frac + t.val_frac < 1 and t.families == ("ridge", "random_forest", "sarimax", "lstm")
