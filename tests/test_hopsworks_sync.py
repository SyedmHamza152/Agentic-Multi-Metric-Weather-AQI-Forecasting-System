"""Tests for the CSV -> Hopsworks sync pipeline (fakes only, no network)."""
import json

import pandas as pd
import pytest

from agentweather.config.settings import HopsworksConfig
from agentweather.pipelines.hopsworks_sync import sync_dataset, _load_state, _save_state
from agentweather.store.csv_store import CSVStore
from agentweather.store.hopsworks_schema import DATASET_MAPPINGS
from agentweather.store.hopsworks_store import HopsworksStore
from fake_hopsworks import FakeProject
from phase2_helpers import raw_weather

CFG = HopsworksConfig()


def make(tmp_path, name="cleaned_weather_features", rows=None, **flags):
    """A features-kind dataset written as CSV, plus a fake-backed HopsworksStore."""
    csv_dir = tmp_path / "processed"
    csv_dir.mkdir(exist_ok=True)
    if rows is None:
        rows = pd.DataFrame({
            "city": "Lahore",
            "timestamp_utc": pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "temperature_c": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "humidity_pct": [50.0] * 6,
        })
    rows.to_csv(csv_dir / f"{name}.csv", index=False)
    project = FakeProject(**flags)
    hw = HopsworksStore(CFG, "k", project=project)
    mapping = DATASET_MAPPINGS[name]
    state = {"datasets": {}, "models": {}, "meta": {}}
    synced = set()
    return hw, CSVStore(csv_dir), mapping, synced, state, tmp_path / "state.json"


def run(hw, csv_store, mapping, synced, state, state_file, **kw):
    return sync_dataset("cleaned_weather_features", mapping, hw, csv_store, synced, state,
                        state_file, kw.get("batch_size", 2), kw.get("dry_run", False))


def test_first_run_uploads_everything_then_second_run_is_a_noop(tmp_path):
    hw, csv_store, mapping, synced, state, sf = make(tmp_path)
    up, failed = run(hw, csv_store, mapping, synced, state, sf)
    assert (up, failed) == (6, 0)
    fg = hw.feature_store.groups[("cleaned_weather_features", 1)]
    assert len(fg.df) == 6
    assert _load_state(sf)["datasets"]["cleaned_weather_features"]

    up2, failed2 = run(hw, csv_store, mapping, synced, state, sf)
    assert (up2, failed2) == (0, 0) and len(fg.df) == 6          # no duplicate uploads


def test_failed_batch_stays_pending_and_is_retried(tmp_path):
    hw, csv_store, mapping, synced, state, sf = make(tmp_path)
    hw.feature_store.flags["fail_insert"] = True                  # group is created with failing inserts
    up, failed = run(hw, csv_store, mapping, synced, state, sf, batch_size=3)
    assert up == 0 and failed == 2                                 # 6 rows / batch 3 -> 2 batches
    # fix the already-created fake group and retry: everything must upload
    fg = hw.feature_store.groups[("cleaned_weather_features", 1)]
    fg.fail_insert = False
    up2, failed2 = run(hw, csv_store, mapping, synced, state, sf, batch_size=3)
    assert failed2 == 0 and up2 == 6
    assert len(fg.df) == 6


def test_updated_row_is_reuploaded(tmp_path):
    hw, csv_store, mapping, synced, state, sf = make(tmp_path)
    run(hw, csv_store, mapping, synced, state, sf)
    # change one temperature value, same keys
    df = csv_store.load("cleaned_weather_features")
    df.loc[0, "temperature_c"] = 99.0
    df.to_csv(csv_store._path("cleaned_weather_features"), index=False)
    up, _ = run(hw, csv_store, mapping, synced, state, sf)
    assert up == 1
    fg = hw.feature_store.groups[("cleaned_weather_features", 1)]
    assert fg.df.loc[fg.df.timestamp_utc == pd.Timestamp("2026-01-01", tz="UTC"), "temperature_c"].iloc[0] == 99.0


def test_dry_run_uploads_nothing(tmp_path):
    hw, csv_store, mapping, synced, state, sf = make(tmp_path)
    up, _ = run(hw, csv_store, mapping, synced, state, sf, dry_run=True)
    assert up == 0 and hw.feature_store.groups == {}


def test_raw_dataset_round_trip(tmp_path):
    csv_dir = tmp_path / "raw"
    csv_dir.mkdir()
    raw_weather(4).to_csv(csv_dir / "openweather_weather.csv", index=False)
    hw = HopsworksStore(CFG, "k", project=FakeProject())
    mapping = DATASET_MAPPINGS["openweather_weather"]
    synced, state, sf = set(), {"datasets": {}, "models": {}, "meta": {}}, tmp_path / "state.json"
    up, failed = sync_dataset("openweather_weather", mapping, hw, CSVStore(csv_dir), synced, state,
                              sf, 10, False)
    assert (up, failed) == (4, 0)
    loaded = hw.load("openweather_weather")
    assert len(loaded) == 4 and loaded["source"].eq("openweather").all()


def test_state_file_is_json_and_atomic(tmp_path):
    sf = tmp_path / "state.json"
    _save_state(sf, {"datasets": {"a": ["h1", "h2"]}})
    assert _load_state(sf)["datasets"] == {"a": ["h1", "h2"]}
    assert json.loads(sf.read_text())["datasets"]["a"] == ["h1", "h2"]
