import math

import pytest

from agentweather.config.settings import HopsworksConfig
from agentweather.registry import LocalModelRegistry, ModelMetadata
from agentweather.registry.hopsworks_registry import HopsworksModelRegistry
from agentweather.utils.exceptions import AgentWeatherError, StorageError
from fake_hopsworks import FakeProject


def meta(rmse=10.0, **kw):
    return ModelMetadata(model_name="aqi_ridge", target_metric="aqi", model_family="ridge",
                         horizons=list(range(1, 25)), feature_columns=["pm25_lag_1h"],
                         feature_schema={"pm25_lag_1h": "float64"}, validation_metrics={"rmse": rmse, "mae": 5.0},
                         training_config={"alpha": 1.0}, **kw)


def artifacts(tmp_path):
    d = tmp_path / "artifact"; d.mkdir(exist_ok=True); (d / "model.bin").write_bytes(b"123"); return d


def test_metadata_round_trip_and_validation():
    m = meta()
    assert ModelMetadata.from_json(m.to_json()) == m
    with pytest.raises(AgentWeatherError):
        meta(rmse=math.nan).validate()
    with pytest.raises(AgentWeatherError):
        ModelMetadata("x", "aqi", "ridge", [], [], {}, {}).validate()


def test_local_registry_versions_and_best_by_validation(tmp_path):
    reg = LocalModelRegistry(tmp_path / "reg")
    a = reg.register("aqi_ridge", artifacts(tmp_path), meta(20.0))
    b = reg.register("aqi_ridge", artifacts(tmp_path), meta(12.0))
    c = reg.register("aqi_ridge", artifacts(tmp_path), meta(15.0))
    assert [a.version, b.version, c.version] == [1, 2, 3]
    assert reg.get_best("aqi_ridge", "rmse", "min").version == 2
    assert reg.get_best("aqi_ridge", "rmse", "max").version == 1
    assert reg.get_latest("aqi_ridge").version == 3
    assert (reg.download("aqi_ridge", 2) / "model.bin").read_bytes() == b"123"


def test_best_of_empty_or_unmeasured_is_none(tmp_path):
    reg = LocalModelRegistry(tmp_path / "reg")
    assert reg.get_best("nothing", "rmse") is None
    reg.register("m", artifacts(tmp_path), meta())
    assert reg.get_best("m", "f1") is None


def test_hopsworks_registry_registers_and_verifies(tmp_path):
    project = FakeProject()
    reg = HopsworksModelRegistry(HopsworksConfig(), "k", project=project)
    r = reg.register("aqi_ridge", artifacts(tmp_path), meta(11.0))
    assert r.version == 1 and "model_metadata.json" in project.mr.models["aqi_ridge"][0].saved_files
    reg.register("aqi_ridge", artifacts(tmp_path), meta(9.0))
    assert reg.get_best("aqi_ridge", "rmse").version == 2
    assert reg.list_versions("unknown") == []


def test_hopsworks_registry_unverified_save_raises(tmp_path):
    project = FakeProject()
    reg = HopsworksModelRegistry(HopsworksConfig(), "k", project=project)
    project.mr.get_models = lambda name: []
    with pytest.raises(StorageError, match="not listed"):
        reg.register("aqi_ridge", artifacts(tmp_path), meta())
