import pandas as pd

from agentweather.config.settings import load_settings
from agentweather.pipelines.feature_pipeline import run_feature_pipeline
from agentweather.store import CSVStore
from agentweather.store.hopsworks_store import HopsworksStore
from agentweather.config.settings import HopsworksConfig
from fake_hopsworks import FakeProject
from phase2_helpers import raw_air, raw_weather


def seeded_store(tmp_path):
    raw = CSVStore(tmp_path / "raw")
    raw.save("openweather_weather", raw_weather(72), ("timestamp_utc", "city"))
    raw.save("openaq_air", raw_air(72, pm25=[30 + i % 20 for i in range(72)]), ("timestamp_utc", "location_id"))
    return raw


def test_end_to_end_csv(tmp_path):
    settings = load_settings()
    raw = seeded_store(tmp_path)
    processed = CSVStore(tmp_path / "processed")
    result = run_feature_pipeline(settings, raw, [processed])
    assert processed.exists("cleaned_weather_features") and processed.exists("forecast_training_targets")
    assert len(result.targets) == len(result.hourly) == 72
    assert result.targets["target_aqi_n_horizons"].iloc[-1] == 0          # newest rows kept, targets unknown
    assert result.air_features["us_aqi"].notna().sum() > 0


def test_end_to_end_into_hopsworks_fake(tmp_path):
    settings = load_settings()
    raw = seeded_store(tmp_path)
    project = FakeProject()
    hw = HopsworksStore(HopsworksConfig(), "k", project=project)
    result = run_feature_pipeline(settings, raw, [hw])
    for name in ("cleaned_weather_features", "cleaned_air_quality_features", "forecast_training_targets"):
        assert len(project.fs.groups[(name, 1)].df) == 72
    # re-running adds nothing: no duplicates
    run_feature_pipeline(settings, raw, [hw])
    assert len(project.fs.groups[("cleaned_air_quality_features", 1)].df) == 72


def test_runs_with_phase1_only_settings_file(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("city: {name: Lahore, country: PK, latitude: 31.5, longitude: 74.3}\n"
                 "openweather: {base_url: x}\naqicn: {base_url: x}\nopenaq: {base_url: x}\n"
                 "storage: {backend: csv}\n")
    s = load_settings(config_path=p)
    assert s.hopsworks.project == "Forecasting_System" and s.forecast.horizon_hours == 24
