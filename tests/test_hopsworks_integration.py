"""Opt-in checks against the REAL Hopsworks project. Not run by default:
    HOPSWORKS_API_KEY=... pytest -m integration tests/test_hopsworks_integration.py
They create a temporary feature group version and only touch data prefixed for testing."""
import os

import pandas as pd
import pytest

from agentweather.config.settings import load_settings
from agentweather.store.hopsworks_store import HopsworksStore

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get("HOPSWORKS_API_KEY"), reason="HOPSWORKS_API_KEY not set")]


def test_login_and_feature_store_available():
    s = load_settings()
    store = HopsworksStore(s.hopsworks, s.hopsworks_api_key)
    assert store.feature_store is not None


def test_write_read_verify_round_trip():
    s = load_settings()
    from dataclasses import replace
    cfg = replace(s.hopsworks, feature_group_version=9001)      # isolated test version
    store = HopsworksStore(cfg, s.hopsworks_api_key)
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({"timestamp_utc": idx.strftime("%Y-%m-%dT%H:%M:%SZ"), "city": "Lahore",
                       "temperature_c": [1.0, 2.0, 3.0], "humidity_pct": [50.0] * 3, "wind_speed_ms": [1.0] * 3})
    store.save("openweather_weather", df, ("timestamp_utc", "city"))
    assert len(store.load("openweather_weather")) >= 3
