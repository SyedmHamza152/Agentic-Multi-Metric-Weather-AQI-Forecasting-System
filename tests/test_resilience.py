"""Outage-resilience tests: Hopsworks failover, checksums, backup, sync recovery,
provenance labeling and the dashboard. All fakes — no network, no real Hopsworks."""
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from agentweather.config.settings import load_settings
from agentweather.pipelines import weather_backfill
from agentweather.store.csv_store import CSVStore
from agentweather.store.resilient_store import ResilientStore
from agentweather.utils.breaker import CircuitBreaker
from agentweather.utils.status_file import read_status


# ---------- tiny fakes ----------

class FailingStore:
    """DataStore whose every call raises — simulates a frozen/unreachable Hopsworks."""
    def __init__(self):
        self.calls = 0

    def save(self, *a, **k):
        self.calls += 1
        raise ConnectionError("quota frozen")

    def load(self, *a, **k):
        self.calls += 1
        raise ConnectionError("quota frozen")

    def exists(self, *a, **k):
        self.calls += 1
        raise ConnectionError("quota frozen")


class _Proxy:
    """Wraps a store and raises on the Nth save — simulates an interruption mid-sync."""
    def __init__(self, inner, fail_on):
        self.inner, self.fail_on, self.calls = inner, fail_on, 0

    def save(self, name, df, pk):
        self.calls += 1
        if self.calls == self.fail_on:
            raise ConnectionError("interrupted")
        return self.inner.save(name, df, pk)


def _weather_df(n=3, start="2026-01-01"):
    return pd.DataFrame({
        "timestamp_utc": pd.date_range(start, periods=n, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "city": "Lahore", "temperature_c": [10.0] * n, "humidity_pct": [50.0] * n,
        "wind_speed_ms": [1.0] * n, "source": "test",
    })


# 1+2. Hopsworks unavailable -> automatic CSV fallback, breaker throttles retries

def test_hopsworks_unavailable_falls_back_to_csv(tmp_path):
    primary, fallback = FailingStore(), CSVStore(tmp_path / "raw")
    store = ResilientStore(primary, fallback, status_path=tmp_path / "storage_status.json",
                           breaker=CircuitBreaker("t", cooldown_seconds=60))
    added = store.save("openmeteo_weather", _weather_df(), ["timestamp_utc", "city"])
    assert added == 3
    assert len(fallback.load("openmeteo_weather")) == 3          # data safe locally
    status = read_status(tmp_path / "storage_status.json")
    assert status["storage"]["hopsworks_ok"] is False
    assert "quota frozen" in status["storage"]["last_error"]


def test_fallback_is_automatic_and_breaker_throttles(tmp_path):
    primary, fallback = FailingStore(), CSVStore(tmp_path / "raw")
    store = ResilientStore(primary, fallback, status_path=tmp_path / "s.json",
                           breaker=CircuitBreaker("t", cooldown_seconds=60))
    store.save("d", _weather_df(), ["timestamp_utc", "city"])
    assert primary.calls == 1                                      # one probe, then breaker opens
    store.save("d", _weather_df(2, "2026-01-02"), ["timestamp_utc", "city"])
    store.load("d")
    assert primary.calls == 1                                      # no repeated probes while open
    assert len(fallback.load("d")) == 5
    assert read_status(tmp_path / "s.json")["breaker"]["open"] is True


def test_load_serves_csv_first_and_recovery_probe(tmp_path):
    """8. Hopsworks recovery: after cooldown the primary is probed again and success closes the breaker."""
    now = [1000.0]
    primary, fallback = FailingStore(), CSVStore(tmp_path / "raw")
    fallback.save("d", _weather_df(), ["timestamp_utc", "city"])
    store = ResilientStore(primary, fallback, status_path=tmp_path / "s.json",
                           breaker=CircuitBreaker("t", cooldown_seconds=100, clock=lambda: now[0]),
                           clock=lambda: now[0])
    store.load("d")                                                # CSV non-empty -> primary not even tried
    assert primary.calls == 0
    fallback._path  # noqa - silence linters
    # force a primary read: empty the fallback view by loading an unknown dataset
    store.load("missing_dataset")
    assert primary.calls == 1                                      # probed, failed, breaker opened
    now[0] += 200                                                  # cooldown elapsed
    primary_ok = type("OK", (), {"load": lambda s, d: pd.DataFrame({"x": [1]})})()
    store.primary = primary_ok
    out = store.load("missing_dataset")
    assert out["x"].iloc[0] == 1
    assert store.breaker.open is False                             # success closed the breaker
    assert read_status(tmp_path / "s.json")["storage"]["hopsworks_ok"] is True


# 3. Local model fallback + serialized artifact integrity

def _register_local_model(registry_dir: Path, name="agentweather_aqi"):
    from agentweather.registry.local_registry import LocalModelRegistry
    from agentweather.registry.metadata import ModelMetadata
    artifact = registry_dir / "_stage"
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "model.joblib").write_bytes(b"fake-model-bytes")
    (artifact / "model_info.json").write_text('{"k": 1}')
    meta = ModelMetadata(model_name=name, target_metric="aqi", model_family="random_forest",
                         horizons=[1, 24], feature_columns=["f1"], feature_schema={},
                         validation_metrics={"rmse": 10.0})
    reg = LocalModelRegistry(registry_dir)
    return reg.register(name, artifact, meta)


def test_local_model_download_when_remote_down(tmp_path):
    from agentweather.registry.local_registry import LocalModelRegistry
    from agentweather.registry.resilient_registry import ResilientRegistry
    from agentweather.registry.checksum import manifest_status

    reg_dir = tmp_path / "registry"
    _register_local_model(reg_dir)
    local = LocalModelRegistry(reg_dir)
    remote = FailingStore()                                        # any failing object works as primary
    resilient = ResilientRegistry(remote, local, status_path=tmp_path / "r.json",
                                  breaker=CircuitBreaker("r", cooldown_seconds=60))
    versions = resilient.list_versions("agentweather_aqi")
    assert [m.version for m in versions] == [1]                    # local model still visible
    path = resilient.download("agentweather_aqi", 1, tmp_path / "dl")
    assert (path / "model.joblib").exists()                        # artifact retrievable for inference
    assert manifest_status(path) == "ok"                           # checksum verified
    assert read_status(tmp_path / "r.json")["registry"]["hopsworks_ok"] is False


def test_checksum_manifest_detects_corruption(tmp_path):
    from agentweather.registry.checksum import manifest_status, write_manifest
    d = tmp_path / "model"
    d.mkdir()
    (d / "a.bin").write_bytes(b"original")
    write_manifest(d)
    assert manifest_status(d) == "ok"
    (d / "a.bin").write_bytes(b"tampered")
    assert manifest_status(d) == "mismatch"
    (d / "artifact_manifest.json").write_text("{not json")
    assert manifest_status(d) == "corrupt"
    (d / "artifact_manifest.json").unlink()
    assert manifest_status(d) == "missing"


# 4+5. Serialized backup export and integrity verification

def _fake_settings(tmp_path):
    return SimpleNamespace(
        project_root=tmp_path, city=SimpleNamespace(name="Lahore"),
        storage=SimpleNamespace(backend="hopsworks", raw_dir=tmp_path / "data/raw",
                                processed_dir=tmp_path / "data/processed"),
        training=SimpleNamespace(registry_backend="hopsworks"),
    )


def _populate_project(root: Path):
    (root / "data/raw").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "data/ledger").mkdir(parents=True)
    pd.DataFrame({"timestamp_utc": ["2026-01-01T00:00:00Z"], "v": [1]}).to_csv(
        root / "data/raw/weather.csv", index=False)
    sqlite3.connect(root / "data/ledger/l.db").close()
    model_dir = root / "models/registry/agentweather_aqi/v1"
    model_dir.mkdir(parents=True)
    (model_dir / "model.joblib").write_bytes(b"serialized-model")
    (model_dir / "model_metadata.json").write_text("{}")
    from agentweather.registry.checksum import write_manifest
    write_manifest(model_dir)
    (root / "data/hopsworks_sync_state.json").write_text("{}")


def test_backup_exports_serialized_models_and_manifest(tmp_path):
    from agentweather.pipelines.backup import create_backup, MANIFEST_NAME
    _populate_project(tmp_path)
    out = create_backup(_fake_settings(tmp_path), tmp_path / "export")
    assert (out / "models/registry/agentweather_aqi/v1/model.joblib").read_bytes() == b"serialized-model"
    assert (out / "data/ledger/l.db").exists()
    manifest = json.loads((out / MANIFEST_NAME).read_text())
    by_path = {e["path"]: e for e in manifest["files"]}
    assert by_path["data/raw/weather.csv"]["rows"] == 1
    assert by_path["data/raw/weather.csv"]["columns"] == ["timestamp_utc", "v"]
    assert all(len(e["sha256"]) == 64 for e in manifest["files"])
    assert len(by_path["models/registry/agentweather_aqi/v1/model.joblib"]["sha256"]) == 64


def test_backup_integrity_verify_and_corruption_detection(tmp_path):
    from agentweather.pipelines.backup import create_backup, verify_backup
    _populate_project(tmp_path)
    out = create_backup(_fake_settings(tmp_path), tmp_path / "export")
    assert verify_backup(out) == []
    (out / "data/raw/weather.csv").write_text("corrupted")
    problems = verify_backup(out)
    assert any("weather.csv" in p for p in problems)


# 6. Duplicate prevention through the resilient store

def test_resilient_store_save_is_idempotent(tmp_path):
    primary, fallback = FailingStore(), CSVStore(tmp_path / "raw")
    store = ResilientStore(primary, fallback, breaker=CircuitBreaker("t"))
    df = _weather_df()
    store.save("d", df, ["timestamp_utc", "city"])
    store.save("d", df, ["timestamp_utc", "city"])               # same rows again
    assert len(fallback.load("d")) == 3                          # no duplicates


# 7. Interrupted synchronization resumes without duplicates or lost rows

def test_interrupted_sync_resumes_pending_rows_only(tmp_path):
    from agentweather.pipelines.hopsworks_sync import sync_dataset, _load_state
    from agentweather.store.hopsworks_store import HopsworksStore
    from agentweather.store.hopsworks_schema import DATASET_MAPPINGS
    from fake_hopsworks import FakeProject
    from phase2_helpers import raw_weather

    from agentweather.config.settings import HopsworksConfig
    hw = HopsworksStore(HopsworksConfig(), "k", project=FakeProject())
    csv_dir = tmp_path / "raw"
    csv_dir.mkdir()
    raw_weather(6).to_csv(csv_dir / "openweather_weather.csv", index=False)
    mapping = DATASET_MAPPINGS["openweather_weather"]
    state = {"datasets": {}, "models": {}, "meta": {}}
    sf = tmp_path / "state.json"

    # wrap the real store so the SECOND batch insert dies mid-run
    proxy = _Proxy(hw, fail_on=2)
    synced = set()
    up, failed = sync_dataset("openweather_weather", mapping, proxy, CSVStore(csv_dir),
                              synced, state, sf, batch_size=3, dry_run=False)
    assert up == 3 and failed == 1                               # first batch persisted
    saved = _load_state(sf)
    assert len(saved["datasets"]["openweather_weather"]) == 3    # progress kept
    # recovery run with the healthy store: only the remaining 3 rows upload
    synced2 = set(saved["datasets"]["openweather_weather"])
    up2, failed2 = sync_dataset("openweather_weather", mapping, hw, CSVStore(csv_dir),
                                synced2, state, sf, batch_size=3, dry_run=False)
    assert (up2, failed2) == (3, 0)
    fg = hw.feature_store.groups[(mapping.spec.name, 1)]
    assert len(fg.df) == 6                                        # complete, no duplicates


# 9. Historical test immutability: pre-provenance DBs migrate without touching rows

def test_ledger_migration_preserves_existing_rows(tmp_path):
    from agentweather.agents.ledger import ForecastLedger, new_id
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE forecast_records(record_id TEXT PRIMARY KEY, run_id TEXT, city TEXT,
        metric TEXT, generated_at_utc TEXT, feature_timestamp_utc TEXT, forecast_timestamp_utc TEXT,
        horizon_hours INTEGER, value REAL, unit TEXT, model_name TEXT, model_version INTEGER,
        model_family TEXT, created_at_utc TEXT)""")
    conn.execute("INSERT INTO forecast_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (new_id(), "r1", "Lahore", "aqi", "2026-01-01T00:00:00+00:00", None,
                  "2026-01-01T01:00:00+00:00", 1, 55.5, "US AQI", "m", 1, "fam", "2026-01-01T00:00:00+00:00"))
    conn.commit()
    conn.close()

    ledger = ForecastLedger(db)                                   # triggers ALTER TABLE migration
    rows = ledger.query("SELECT * FROM forecast_records")
    assert len(rows) == 1
    assert rows[0]["value"] == 55.5 and rows[0]["metric"] == "aqi"   # untouched
    assert rows[0]["provenance"] == "operational"                    # labeled, not rewritten


# 10. Backtest provenance labeling

def test_backtest_provenance_labeling(tmp_path):
    from agentweather.agents.forecast_agent import forecast_to_dict
    from agentweather.agents.ledger import ForecastLedger
    from agentweather.forecasting.service import ForecastService, PROVENANCE_LABELS
    from agentweather.registry.local_registry import LocalModelRegistry

    settings = load_settings()
    registry = LocalModelRegistry(tmp_path / "empty-registry")
    service = ForecastService(settings, registry)
    table = pd.DataFrame(index=pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC"))

    bt = service.forecast(table=table, now=pd.Timestamp("2026-01-03", tz="UTC"),
                          save=False, provenance="backtest")
    assert bt.provenance == "backtest"
    d = forecast_to_dict(bt)
    assert d["provenance"] == "backtest"
    with pytest.raises(ValueError):
        service.forecast(table=table, save=False, provenance="bogus")
    assert set(PROVENANCE_LABELS) == {"operational", "backtest", "historical_observation", "reanalysis"}

    # ledger stores the label per forecast run
    ledger = ForecastLedger(tmp_path / "l.db")
    fake_forecast = {"generated_at_utc": "2026-01-03T00:00:00+00:00", "feature_timestamp_utc": None,
                     "city": "Lahore", "provenance": "backtest",
                     "metrics": {"aqi": {"status": "ok", "unit": "US AQI", "model_name": "m",
                                         "model_version": 1, "model_family": "fam",
                                         "values": [{"forecast_timestamp_utc": "2026-01-03T01:00:00+00:00",
                                                     "horizon_hours": 1, "value": 10.0}]}}}
    ledger.add_forecast_run("run-bt", fake_forecast, "Lahore", pd.Timestamp.now(tz="UTC"))
    fake_forecast["provenance"] = "operational"
    fake_forecast["metrics"]["aqi"]["values"][0]["forecast_timestamp_utc"] = "2026-01-03T02:00:00+00:00"
    ledger.add_forecast_run("run-op", fake_forecast, "Lahore", pd.Timestamp.now(tz="UTC"))
    prov = {r["provenance"] for r in ledger.query("SELECT DISTINCT provenance FROM forecast_records")}
    assert prov == {"backtest", "operational"}


# 11. Weather backfill: missing timestamps only, sources preserved, no fabricated UV

def test_backfill_fills_only_missing_timestamps(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    existing = pd.DataFrame({
        "timestamp_utc": ["2026-01-01T00:00:00Z", "2026-01-01T03:00:00Z"],   # 01:00 and 02:00 missing
        "city": "Lahore", "temperature_c": [10.0, 13.0], "humidity_pct": [50.0, 50.0],
        "wind_speed_ms": [1.0, 1.0], "source": "openmeteo_archive",
    })
    existing.to_csv(raw / "openmeteo_weather.csv", index=False)

    fetched = pd.DataFrame({
        "timestamp_utc": ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z",
                          "2026-01-01T02:00:00Z", "2026-01-01T03:00:00Z"],
        "city": "Lahore", "temperature_c": [9.0, 10.5, 12.0, 13.5], "humidity_pct": [50.0] * 4,
        "wind_speed_ms": [1.0] * 4, "source": "openmeteo_archive", "uv_index": [None] * 4,
        "rain_probability": [None] * 4,
    })

    class FakeClient:
        def __init__(self, *a, **k): pass
        def fetch_history(self, start, end):
            return fetched

    monkeypatch.setattr(weather_backfill, "OpenMeteoClient", FakeClient)
    settings = load_settings()
    now = pd.Timestamp("2026-02-01", tz="UTC").to_pydatetime()       # gaps are old enough for archive
    summary = weather_backfill.run_backfill(settings, CSVStore(raw), now=now)
    assert summary["missing_hours"] == 2 and summary["appended_rows"] == 2

    out = pd.read_csv(raw / "openmeteo_weather.csv")
    assert len(out) == 4                                              # 2 existing + 2 filled
    assert out["source"].eq("openmeteo_archive").all() or \
        set(out["source"]) <= {"openmeteo_archive"}
    new_rows = out[out["timestamp_utc"].isin(["2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"])]
    assert new_rows["uv_index"].isna().all() if "uv_index" in new_rows else True  # never fabricated
    # existing rows untouched
    assert out[out["timestamp_utc"] == "2026-01-01T00:00:00Z"]["temperature_c"].iloc[0] == 10.0


def test_backfill_gap_detection_respects_archive_lag():
    missing = pd.DatetimeIndex(["2026-01-01 05:00", "2026-01-01 06:00", "2026-01-01 07:00",
                                "2026-01-10 05:00"], tz="UTC")
    now = pd.Timestamp("2026-01-12", tz="UTC").to_pydatetime()
    gaps = weather_backfill.backfillable_gaps(missing, now, archive_lag_days=5)
    # the Jan-10 hour is inside the 5-day lag window -> excluded; the contiguous run is one gap
    assert gaps == [(pd.Timestamp("2026-01-01 05:00", tz="UTC"), pd.Timestamp("2026-01-01 08:00", tz="UTC"))]


# 12. Dashboard source and timestamp come from live metadata

def test_dashboard_renders_live_metadata_and_pkt():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
    import dashboard

    assert dashboard._pkt("2026-01-01T00:00:00Z") == "2026-01-01 05:00 PKT"   # UTC -> Asia/Karachi
    status = {
        "generated_utc": "2026-01-01T00:00:00+00:00", "city": "Lahore",
        "storage_backend": "hopsworks", "registry_backend": "hopsworks",
        "hopsworks": {"available": False, "probe_detail": "quota frozen", "last_probe_utc": None},
        "sync": {"last_run_utc": None, "uploaded": 0, "failures": 2,
                 "pending_rows": {"openmeteo_weather": 17856}, "pending_total": 17856},
        "storage_failover": {"engaged": True, "hopsworks_ok": False, "active": "csv",
                             "last_error": "quota frozen", "updated_utc": None, "breaker_open": True},
        "registry_failover": {"engaged": True, "preferred": "hopsworks", "hopsworks_ok": True,
                              "active_fallback": "local", "last_error": "", "updated_utc": None,
                              "breaker_open": False},
        "last_ingestion_utc": "2026-12-29T18:00:00Z", "last_forecast_utc": "2026-12-29T20:00:00Z",
        "last_agent_run_utc": None, "provenance_counts": {"operational": 504, "backtest": 24},
        "serving_models": {"aqi": {"model": "agentweather_aqi v2", "family": "random_forest",
                                   "since_utc": "2026-12-29T20:00:00Z"}},
    }
    html_out = dashboard.render_html(status)
    assert "2026-01-01 05:00 PKT" in html_out                     # generated timestamp in PKT
    assert "hopsworks" in html_out and "quota frozen" in html_out  # live backend + probe detail
    assert "17,856" in html_out                                   # pending sync rows
    assert "agentweather_aqi v2" in html_out                      # serving model version
    assert "backtest" in html_out and "operational" in html_out   # provenance labels
    assert "fallback ACTIVE" in html_out                          # failover state derived, not hardcoded
