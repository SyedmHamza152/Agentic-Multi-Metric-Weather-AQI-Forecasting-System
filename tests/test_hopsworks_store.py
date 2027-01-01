import pandas as pd
import pytest

from agentweather.config.settings import HopsworksConfig
from agentweather.store.csv_store import CSVStore
from agentweather.store.hopsworks_schema import validate_frame, CLEANED_AIR, RAW_WEATHER
from agentweather.store.hopsworks_store import HopsworksStore, connect_project
from agentweather.utils.exceptions import (
    ConfigError, HopsworksConnectionError, PolicyError, SchemaError, StorageError,
)
from fake_hopsworks import FakeProject
from phase2_helpers import raw_air, raw_weather

CFG = HopsworksConfig()
KEYS = ("timestamp_utc", "city")


def make_store(tmp_path=None, **flags):
    project = FakeProject(**flags)
    fallback = CSVStore(tmp_path) if tmp_path else None
    return HopsworksStore(CFG, "secret-key", fallback=fallback, project=project), project


def test_save_creates_group_with_keys_and_verifies(tmp_path):
    store, project = make_store(tmp_path)
    added = store.save("openweather_weather", raw_weather(5), KEYS)
    fg = project.fs.groups[("raw_weather_observations", 1)]
    assert added == 5 and len(fg.df) == 5
    assert fg.primary_key == ["city", "source", "timestamp_utc"] and fg.event_time == "timestamp_utc"
    assert fg.df["source"].eq("openweather").all()


def test_no_duplicates_when_saving_twice(tmp_path):
    store, project = make_store(tmp_path)
    store.save("openweather_weather", raw_weather(5), KEYS)
    added_again = store.save("openweather_weather", raw_weather(5), KEYS)
    assert added_again == 0 and len(project.fs.groups[("raw_weather_observations", 1)].df) == 5


def test_duplicates_inside_one_batch_are_collapsed(tmp_path):
    store, project = make_store(tmp_path)
    df = pd.concat([raw_weather(3), raw_weather(3)], ignore_index=True)
    store.save("openweather_weather", df, KEYS)
    assert len(project.fs.groups[("raw_weather_observations", 1)].df) == 3


def test_round_trip_restores_phase1_columns(tmp_path):
    store, _ = make_store(tmp_path)
    original = raw_weather(4)
    store.save("openweather_weather", original, KEYS)
    loaded = store.load("openweather_weather")
    assert loaded["timestamp_utc"].tolist() == original["timestamp_utc"].tolist()
    assert loaded["timestamp_utc"].iloc[0].endswith("Z") and "source_detail" not in loaded.columns


def test_air_providers_share_one_group_without_mixing(tmp_path):
    store, project = make_store(tmp_path)
    store.save("openaq_air", raw_air(3), KEYS)
    ow = pd.DataFrame({"timestamp_utc": ["2026-01-01T00:00:00Z"], "city": "Lahore", "ow_aqi": [4.0], "pm2_5": [50.0]})
    store.save("openweather_air", ow, KEYS)
    fg = project.fs.groups[("raw_air_quality_observations", 1)]
    assert set(fg.df["source"]) == {"openaq", "openweather"}
    assert fg.df.loc[fg.df.source == "openweather", "ow_aqi_1to5"].iloc[0] == 4.0
    assert "us_aqi" not in fg.df.columns                                 # 1-5 index never named as US AQI
    assert store.load("openweather_air")["pm2_5"].iloc[0] == 50.0


def test_aqicn_is_not_archived_in_hopsworks(tmp_path):
    store, project = make_store(tmp_path)
    df = pd.DataFrame({"timestamp_utc": ["2026-01-01T00:00:00Z"], "station_id": ["1"], "aqi": [100]})
    store.save("aqicn_air", df, ("timestamp_utc", "station_id"))
    assert project.fs.groups == {}
    assert (tmp_path / "aqicn_air.csv").exists()


def test_aqicn_without_fallback_raises_policy_error():
    store, _ = make_store()
    with pytest.raises(PolicyError):
        store.save("aqicn_air", pd.DataFrame({"a": [1]}), ("a",))


def test_unconfirmed_write_is_an_error_not_a_success(tmp_path):
    store, _ = make_store(tmp_path, drop_inserts=True)
    with pytest.raises(StorageError):
        store.save("openweather_weather", raw_weather(3), KEYS)


def test_failed_insert_raises(tmp_path):
    store, _ = make_store(tmp_path, fail_insert=True)
    with pytest.raises(StorageError, match="Insert"):
        store.save("openweather_weather", raw_weather(3), KEYS)


def test_schema_validation_lists_problems():
    bad = pd.DataFrame({"city": ["Lahore"], "Bad-Name": [1.0]})
    with pytest.raises(SchemaError) as err:
        validate_frame(bad, CLEANED_AIR)
    assert "timestamp_utc" in str(err.value) and "Bad-Name" in str(err.value)
    naive = pd.DataFrame({"city": ["L"], "timestamp_utc": [pd.Timestamp("2026-01-01")]})
    with pytest.raises(SchemaError, match="timezone-aware"):
        validate_frame(naive, CLEANED_AIR)


def test_changed_columns_vs_existing_group_are_rejected():
    store, _ = make_store()
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    a = pd.DataFrame({"city": "Lahore", "timestamp_utc": idx, "x": 1.0})
    store.save("cleaned_air_quality_features", a, ("city", "timestamp_utc"))
    with pytest.raises(SchemaError, match="differ"):
        store.save("cleaned_air_quality_features", a.assign(y=2.0), ("city", "timestamp_utc"))


def test_missing_api_key_is_a_config_error():
    with pytest.raises(ConfigError):
        connect_project(CFG, None, login=lambda **k: None)


def test_connection_retries_then_fails_without_leaking_the_key():
    calls = []
    def login(**kw):
        calls.append(kw)
        raise RuntimeError("bad key secret-key")
    with pytest.raises(HopsworksConnectionError) as err:
        connect_project(HopsworksConfig(max_retries=3, retry_wait_seconds=0), "secret-key", login=login, sleep=lambda s: None)
    assert len(calls) == 3 and "secret-key" not in str(err.value)
    assert calls[0]["project"] == "Forecasting_System" and calls[0]["port"] == 443


def test_connection_recovers_after_transient_failure():
    state = {"n": 0}
    def login(**kw):
        state["n"] += 1
        if state["n"] < 2:
            raise RuntimeError("temporary")
        return "project"
    assert connect_project(HopsworksConfig(retry_wait_seconds=0), "k", login=login, sleep=lambda s: None) == "project"


def test_all_missing_columns_get_a_real_dtype():
    """An all-None column would infer as Arrow `null`, which Hopsworks rejects."""
    from agentweather.store.hopsworks_store import _avro_safe
    from agentweather.store.hopsworks_schema import RAW_WEATHER
    import numpy as np
    idx = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
    df = pd.DataFrame({"timestamp_utc": idx, "city": ["Lahore"] * 2})
    for col, kind in RAW_WEATHER.columns.items():
        if col not in df.columns:
            df[col] = None
    store, project = make_store()
    store.save("openweather_weather", df, KEYS)
    fg_df = project.fs.groups[("raw_weather_observations", 1)].df
    assert fg_df["weather_description"].eq("").all()          # string kind: "" keeps the type
    assert np.issubdtype(fg_df["precipitation_mm"].dtype, np.floating)
    safe = _avro_safe(pd.DataFrame({"a": [None, None], "b": ["x", None]}))
    assert safe["a"].isna().all() and safe["a"].dtype == float
    assert safe["b"].tolist() == ["x", None]


def test_get_store_selects_backend(tmp_path):
    from agentweather.config.settings import load_settings
    from agentweather.store import get_store
    from agentweather.store.resilient_store import ResilientStore
    s = load_settings()
    from dataclasses import replace
    hs = replace(s, storage=replace(s.storage, backend="hopsworks"), hopsworks_api_key="k")
    store = get_store(hs)
    assert isinstance(store, ResilientStore)
    assert isinstance(store.primary, HopsworksStore)
    cs = replace(s, storage=replace(s.storage, backend="csv"))
    assert type(get_store(cs)).__name__ == "CSVStore"
