import json

import numpy as np
import pandas as pd
import pytest

import agentweather.agents.forecast_agent as fa
from agentweather.agents.alert_agent import evaluate_alerts, numbers_in, only_known_numbers, run_alert_agent
from agentweather.agents.alert_rules import load_alert_rules
from agentweather.agents.drift_agent import detect_data_drift, detect_model_drift, psi, run_drift_agent
from agentweather.agents.forecast_agent import forecast_to_dict, run_forecast_agent
from agentweather.agents.report_agent import (build_facts, make_validator, parse_report_json, run_report_agent,
                                              template_report)
from agentweather.agents.retraining import resolve_pending, run_retraining_requests
from agentweather.agents.runner import ROUTES, ROUTE_TARGETS, route_after_alert, route_after_forecast, run_sequential
from agentweather.agents.state import initial_state
from agentweather.config.settings import DriftConfig
from phase3_helpers import synthetic_table
from phase4_helpers import (FakeRegistry, FakeResp, FakeSession, NOW, ROOT, make_ctx, make_forecast, registered)


def state_for(values, ctx, metric="aqi", unit="US AQI", **extra):
    st = initial_state(NOW)
    st.update(forecast=forecast_to_dict(make_forecast(values, metric, unit)), forecast_run_ok=True, data_ready=True, **extra)
    return st


# ---------------- alerts ----------------
def test_rules_file_loads_and_is_ordered():
    r = load_alert_rules(ROOT / "config" / "alert_rules.yaml")
    assert {"aqi_high", "heat", "heavy_rain"} <= {x.id for x in r.rules}


def test_no_alert_below_thresholds():
    ctx = make_ctx()
    st = state_for([60] * 24, ctx)
    assert evaluate_alerts(st["forecast"], ctx, "r", NOW) == []


def test_alert_picks_highest_severity_and_peak_hour():
    ctx = make_ctx()
    vals = [90] * 10 + [160, 210, 180] + [90] * 11
    alerts = {a["target_audience"]: a for a in evaluate_alerts(state_for(vals, ctx)["forecast"], ctx, "r", NOW)}
    assert alerts["general"]["severity"] == "high" and alerts["general"]["expected_value"] == 210
    assert alerts["general"]["threshold"] == 201 and alerts["general"]["rule_id"] == "aqi_high"
    assert alerts["sensitive"]["severity"] == "high"
    assert alerts["general"]["window_start_utc"] == alerts["general"]["window_end_utc"]   # only one hour reaches 201
    assert pd.Timestamp(alerts["general"]["forecast_timestamp_utc"]) == NOW.floor("h") + pd.Timedelta(hours=12)
    assert "210" in alerts["general"]["explanation"] and "PKT" in alerts["general"]["explanation"]


def test_alert_exactly_at_threshold_fires_and_just_below_does_not():
    ctx = make_ctx()
    assert evaluate_alerts(state_for([151] + [50] * 23, ctx)["forecast"], ctx, "r", NOW)
    assert not [a for a in evaluate_alerts(state_for([150.9] + [50] * 23, ctx)["forecast"], ctx, "r", NOW)
                if a["target_audience"] == "general"]


def test_unavailable_metric_creates_no_alert():
    ctx = make_ctx()
    fc = forecast_to_dict(make_forecast([], status="unavailable"))
    assert evaluate_alerts(fc, ctx, "r", NOW) == []


def test_alert_agent_stores_and_dedupes_within_cooldown():
    ctx = make_ctx()
    vals = [250] * 24
    out1 = run_alert_agent(state_for(vals, ctx), ctx)
    assert out1["new_alerts"] and ctx.ledger.count("alert_records") == len(out1["alerts"])
    out2 = run_alert_agent({**state_for(vals, ctx), "run_id": "second"}, ctx.__class__(**{**ctx.__dict__}))
    assert out2["alerts"] and not out2["new_alerts"]               # same alert, no repeat notification
    out3 = run_alert_agent({**state_for([350] * 24, ctx), "run_id": "third"}, ctx)
    assert any(a["severity"] == "critical" for a in out3["new_alerts"])   # escalation is new again


def test_report_decision_daily_once_and_alert_update():
    ctx = make_ctx()
    out = run_alert_agent(state_for([60] * 24, ctx), ctx)
    assert out["report_requested"] and out["report_reason"] == "daily"
    ctx.ledger.add_report({"report_id": "x", "run_id": "r", "kind": "daily", "created_at_utc": NOW.isoformat(),
                           "generated_by": "template", "headline": "h", "body": "b", "advice": "a"})
    assert not run_alert_agent(state_for([60] * 24, ctx), ctx)["report_requested"]
    big = run_alert_agent(state_for([260] * 24, ctx), ctx)          # a new high alert, but the last report is within the cooldown
    assert big["new_alerts"] and not big["report_requested"]
    ctx.ledger.query  # noqa
    later = NOW + pd.Timedelta(hours=7)
    st = state_for([260] * 24, ctx)
    st["now_utc"] = later.isoformat()
    ctx.ledger.add_alerts([])
    from agentweather.agents.alert_agent import decide_report
    new = [{"severity": "high"}]
    assert decide_report(st, ctx, new, later) == (True, "alert_update")


def test_report_not_requested_without_forecast():
    ctx = make_ctx()
    st = initial_state(NOW)
    st.update(forecast={"metrics": {}}, forecast_run_ok=False)
    from agentweather.agents.alert_agent import decide_report
    assert decide_report(st, ctx, [], NOW) == (False, "no forecast available")


def test_number_guard():
    assert numbers_in("AQI 210.5 in 24 hours") == [210.5, 24.0]
    assert only_known_numbers("reaches 210", [210.0, 201.0])[0]
    assert not only_known_numbers("reaches 300", [210.0, 201.0])[0]


def test_llm_alert_rephrase_rejects_invented_numbers():
    good = FakeResp(200, "Air quality is forecast to reach 250 later; take care.")
    bad = FakeResp(200, "Air quality will hit 999, stay home.")
    for resp, expect_text in ((good, True), (bad, False)):
        ctx = make_ctx(session=FakeSession(resp), llm_explain_alerts=True)
        out = run_alert_agent(state_for([250] * 24, ctx), ctx)
        texts = [a["llm_explanation"] for a in out["alerts"] if a["severity"] != "low"]
        assert any(texts) == expect_text
        assert all(a["severity"] in ("low", "medium", "high", "critical") for a in out["alerts"])   # LLM cannot change it


# ---------------- report ----------------
def report_state(ctx, vals=None):
    vals = vals or [120 + i * 5 for i in range(24)]
    st = state_for(vals, ctx)
    st["observations"] = {"aqi": {"value": 118.0, "observed_at_utc": (NOW - pd.Timedelta(hours=1)).isoformat()}}
    st["alerts"] = run_alert_agent(st, ctx)["alerts"]
    st["report_reason"] = "daily"
    return st


def test_template_report_uses_only_facts_and_marks_forecast():
    ctx = make_ctx(llm_enabled=False)
    st = report_state(ctx)
    facts = build_facts(st, ctx)
    rep = template_report(facts)
    assert "forecast" in (rep["headline"] + rep["body"]).lower()
    assert make_validator(facts)(json.dumps(rep))[0]                 # fallback passes the same rules as the LLM
    assert facts["latest_observations"]["aqi"]["value"] == 118.0 and "observed" in rep["body"].lower()


def test_report_falls_back_without_key():
    ctx = make_ctx(key=None)
    out = run_report_agent(report_state(ctx), ctx)
    r = out["report"]
    assert r["generated_by"] == "template" and "GROQ_API_KEY" in r["fallback_reason"]
    assert ctx.ledger.count("weather_reports") == 1 and ctx.llm.calls_made == 0


def test_report_uses_valid_llm_json():
    ctx = make_ctx()
    st = report_state(ctx)
    facts = build_facts(st, ctx)
    mx = facts["forecast"]["aqi"]["max"]
    text = json.dumps({"headline": f"Lahore AQI forecast to reach {mx:.0f}", "body": f"US AQI is forecast to peak at {mx:.0f} "
                       "within the next 24 hours.", "advice": "Limit outdoor exertion; sensitive groups should stay indoors."})
    ctx.llm.session = FakeSession(FakeResp(200, "```json\n" + text + "\n```"))
    r = run_report_agent(st, ctx)["report"]
    assert r["generated_by"] == "llm" and r["model"] and r["llm_call_id"]


@pytest.mark.parametrize("content,why", [
    ("not json at all", "JSON"),
    (json.dumps({"headline": "AQI forecast 999", "body": "forecast of 999", "advice": "stay in"}), "number"),
    (json.dumps({"headline": "Air is bad", "body": "It is bad.", "advice": "stay in"}), "forecast"),
    (json.dumps({"headline": "x" * 300, "body": "forecast", "advice": "a"}), "longer"),
    (json.dumps({"headline": "forecast", "body": "forecast"}), "JSON"),
])
def test_invalid_llm_report_falls_back(content, why):
    ctx = make_ctx(session=FakeSession(FakeResp(200, content)))
    r = run_report_agent(report_state(ctx), ctx)["report"]
    assert r["generated_by"] == "template" and r["fallback_reason"].startswith("LLM invalid_response")
    assert why in r["fallback_reason"]


@pytest.mark.parametrize("resp", [FakeResp(429), FakeResp(401), FakeResp(500)])
def test_report_survives_llm_outage(resp):
    ctx = make_ctx(session=FakeSession(resp))
    r = run_report_agent(report_state(ctx), ctx)["report"]
    assert r["generated_by"] == "template" and r["body"]


def test_parse_report_json_fence_and_missing_keys():
    assert parse_report_json('```json\n{"headline":"a","body":"b","advice":"c"}\n```') == {"headline": "a", "body": "b", "advice": "c"}
    assert parse_report_json('{"headline":"a"}') is None


# ---------------- forecast agent ----------------
def test_forecast_agent_with_empty_registry_reports_unavailable_not_invented():
    ctx = make_ctx(table=synthetic_table(500))
    st = initial_state(pd.Timestamp("2026-01-21 12:00", tz="UTC"))
    out = run_forecast_agent(st, ctx)
    assert out["_status"] == "no_forecast" and not out["forecast_run_ok"]
    assert all(f["status"] != "ok" for f in out["forecast"]["metrics"].values())
    assert ctx.ledger.count("forecast_records") == 0


def test_forecast_agent_serialises_and_stores(monkeypatch):
    class FakeService:
        def __init__(self, *a, **k): pass
        def forecast(self, table=None, now=None, save=False):
            return make_forecast([100 + i for i in range(24)])
    monkeypatch.setattr(fa, "ForecastService", FakeService)
    ctx = make_ctx(table=synthetic_table(500))
    out = run_forecast_agent(initial_state(NOW), ctx)
    assert out["forecast_run_ok"] and ctx.ledger.count("forecast_records") == 24
    json.dumps(out["forecast"])                                      # state must be JSON-safe
    assert out["_status"] == "ok" and out["feature_ref"]["feature_timestamp_utc"]
    assert set(out["observations"]) <= {"aqi", "temperature", "humidity", "wind_speed", "uv_index", "precipitation", "rain_probability", "wind_direction"}


def test_prepare_data_fails_on_empty_table():
    ctx = make_ctx(table=pd.DataFrame())
    with pytest.raises(RuntimeError):
        fa.prepare_data(initial_state(NOW), ctx)


# ---------------- drift ----------------
def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.1
    assert psi(a, rng.normal(3, 1, 500)) > 0.25
    assert psi(np.ones(100), np.ones(50)) is None


def test_data_drift_detected_when_live_features_shift():
    t = synthetic_table(600)
    cols = [c for c in t.columns if not c.startswith("target_") and t[c].dtype.kind == "f"][:12]
    cfg = DriftConfig()
    ref_end = t.index[400]
    now = t.index[-1]
    stable = detect_data_drift(t, cols, t.index[0], ref_end, now, cfg)
    assert stable["status"] == "evaluated"
    shifted = t.copy()
    shifted.loc[shifted.index > now - pd.Timedelta(hours=72), cols] += 1000
    res = detect_data_drift(shifted, cols, t.index[0], ref_end, now, cfg)
    assert res["drifted"] and res["fraction_drifted"] >= cfg.feature_breach_fraction


def test_data_drift_insufficient_data_is_not_a_verdict():
    t = synthetic_table(600)
    res = detect_data_drift(t.iloc[:50], ["temperature_c"], t.index[0], t.index[10], t.index[40], DriftConfig())
    assert res["status"] == "insufficient_data" and not res["drifted"]


def _forecast_frame(obs, pred):
    return pd.DataFrame({"forecast_timestamp_utc": obs.index, "value": pred})


def model_table(n=200):
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    truth = pd.Series(100 + 10 * np.sin(np.arange(n) / 5), index=idx)
    return pd.DataFrame({"target_aqi_h1": truth.shift(-1)}, index=idx).assign(), truth


def test_model_drift_ratio_and_trend():
    table, truth = model_table()
    obs = truth.iloc[:-1]
    cfg = DriftConfig()
    good = detect_model_drift(table, "aqi", _forecast_frame(obs, obs.to_numpy() + 2), {"rmse": 10.0}, cfg)
    assert good["status"] == "evaluated" and not good["drifted"]
    err = np.linspace(5, 80, len(obs))                                # error grows over time
    bad = detect_model_drift(table, "aqi", _forecast_frame(obs, obs.to_numpy() + err), {"rmse": 10.0}, cfg)
    assert bad["drifted"] and bad["error_trend"] == "worsening" and bad["error_slope_per_day"] > 0
    assert bad["ratio_to_validation"] > cfg.error_ratio_threshold


def test_model_drift_needs_enough_pairs():
    table, truth = model_table()
    few = _forecast_frame(truth.iloc[:10], truth.iloc[:10].to_numpy() + 99)
    res = detect_model_drift(table, "aqi", few, {"rmse": 1.0}, DriftConfig())
    assert res["status"] == "insufficient_history" and not res["drifted"]
    assert detect_model_drift(table, "aqi", pd.DataFrame(), {"rmse": 1.0}, DriftConfig())["status"] == "insufficient_history"


def test_drift_agent_records_one_event_and_one_retraining_request():
    t = synthetic_table(600)
    reg = FakeRegistry({"agentweather_aqi": registered("aqi", t)})
    ctx = make_ctx(table=t, registry=reg)
    now = t.index[-1]
    obs = t["target_aqi_h1"].shift(1).dropna()
    obs = obs[obs.index > now - pd.Timedelta(hours=100)]
    rows = {"aqi": {"status": "ok", "unit": "US AQI", "model_name": "m", "model_version": 1, "model_family": "ridge",
                    "values": [{"forecast_timestamp_utc": ts.isoformat(), "horizon_hours": 1, "value": float(v) + 500}
                               for ts, v in obs.items()]}}
    ctx.ledger.add_forecast_run("old", {"generated_at_utc": now.isoformat(), "feature_timestamp_utc": None, "metrics": rows},
                                "Lahore", now)
    for i in range(3):                                               # repeated runs: still one event, one request
        st = {**initial_state(now), "run_id": f"run{i}"}
        out = run_drift_agent(st, ctx)
        assert any(e["kind"] == "model" for e in out["drift_events"])
        run_retraining_requests({**st, **out}, ctx)
    model_events = ctx.ledger.query("SELECT * FROM drift_events WHERE kind='model'")
    assert len(model_events) == 1 and model_events[0]["seen_count"] == 3
    reqs = ctx.ledger.query("SELECT * FROM retraining_requests WHERE metric='aqi'")
    assert len(reqs) == 1 and reqs[0]["status"] == "pending"
    assert resolve_pending(ctx.ledger, "completed", "done", now) >= 1
    assert ctx.ledger.pending_retraining() == []
    assert {r["status"] for r in ctx.ledger.query("SELECT status FROM drift_events")} == {"resolved"}


def test_drift_agent_with_no_registered_models_is_quiet():
    ctx = make_ctx()
    out = run_drift_agent(initial_state(NOW), ctx)
    assert out["drift_events"] == [] and out["drift"] == {"data": {}, "model": {}}


# ---------------- routing and failure handling ----------------
def test_routers_cover_declared_targets():
    for name, targets in ROUTE_TARGETS.items():
        probes = [{}, {"data_ready": True, "forecast_run_ok": True, "report_requested": True, "drift_events": [{"x": 1}]}]
        assert {ROUTES[name](p) for p in probes} <= set(targets)
    assert route_after_forecast({"forecast_run_ok": False}) == "drift"
    assert route_after_alert({"report_requested": False}) == "drift"


def test_sequential_run_with_no_models_completes_degraded_without_crash():
    ctx = make_ctx(table=synthetic_table(500))
    st = run_sequential(ctx, initial_state(pd.Timestamp("2026-01-21 12:00", tz="UTC")))
    assert st["agent_status"]["forecast_agent"] == "no_forecast"
    assert st["agent_status"]["alert_agent"] == "skipped" and st["agent_status"]["workflow"] == "degraded"
    logs = ctx.ledger.query("SELECT agent, status FROM agent_execution_logs")
    assert {"data_preparation", "forecast_agent", "drift_agent", "workflow"} <= {r["agent"] for r in logs}


def test_failing_agent_is_recorded_and_workflow_continues(monkeypatch):
    def boom(state, ctx):
        raise ValueError("model exploded")
    monkeypatch.setattr("agentweather.agents.runner.run_forecast_agent", boom)
    ctx = make_ctx(table=synthetic_table(500))
    st = run_sequential(ctx, initial_state(NOW))
    assert st["agent_status"]["forecast_agent"] == "failed" and st["agent_status"]["drift_agent"] in ("ok", "degraded")
    assert st["errors"][0]["agent"] == "forecast_agent" and "model exploded" in st["errors"][0]["error"]
    assert ctx.ledger.query("SELECT COUNT(*) n FROM agent_execution_logs WHERE status='failed'")[0]["n"] == 1   # no retry for a logic error


def test_transient_error_is_retried_then_succeeds(monkeypatch):
    calls = {"n": 0}
    def flaky(state, ctx):
        calls["n"] += 1
        if calls["n"] < 2:
            raise ConnectionError("temporary")
        return {"forecast": {"metrics": {}}, "forecast_run_ok": False, "_status": "no_forecast"}
    monkeypatch.setattr("agentweather.agents.runner.run_forecast_agent", flaky)
    ctx = make_ctx(table=synthetic_table(500))
    st = run_sequential(ctx, initial_state(NOW))
    assert calls["n"] == 2 and st["agent_status"]["forecast_agent"] == "no_forecast" and not st["errors"]


def test_missing_data_stops_early_and_marks_failed():
    ctx = make_ctx(table=pd.DataFrame())
    st = run_sequential(ctx, initial_state(NOW))
    assert st["agent_status"]["workflow"] == "failed" and st["agent_status"]["forecast_agent"] == "skipped"


def test_full_run_with_alert_report_and_template(monkeypatch):
    class FakeService:
        def __init__(self, *a, **k): pass
        def forecast(self, table=None, now=None, save=False):
            return make_forecast([180 + i for i in range(24)])
    monkeypatch.setattr(fa, "ForecastService", FakeService)
    ctx = make_ctx(key=None, table=synthetic_table(500))
    st = run_sequential(ctx, initial_state(NOW))
    assert st["new_alerts"] and st["report"]["generated_by"] == "template"
    assert st["agent_status"]["weather_report_agent"] == "degraded"
    assert ctx.ledger.count("alert_records") and ctx.ledger.count("weather_reports") == 1


def test_langgraph_graph_matches_sequential(monkeypatch):
    pytest.importorskip("langgraph")
    from agentweather.agents.graph import run_workflow
    class FakeService:
        def __init__(self, *a, **k): pass
        def forecast(self, table=None, now=None, save=False):
            return make_forecast([60] * 24)
    monkeypatch.setattr(fa, "ForecastService", FakeService)
    a = run_workflow(make_ctx(key=None, table=synthetic_table(500)), initial_state(NOW), True)
    b = run_workflow(make_ctx(key=None, table=synthetic_table(500)), initial_state(NOW), False)
    assert a["agent_status"] == b["agent_status"]


def test_graph_without_langgraph_gives_clear_error():
    try:
        import langgraph  # noqa
        pytest.skip("langgraph installed")
    except ImportError:
        from agentweather.agents.graph import build_graph
        from agentweather.utils.exceptions import ConfigError
        with pytest.raises(ConfigError):
            build_graph(make_ctx())


def test_history_api():
    from agentweather.observability.history import ExecutionHistory
    ctx = make_ctx(table=synthetic_table(500))
    run_sequential(ctx, initial_state(NOW))
    h = ExecutionHistory(ctx.ledger)
    assert len(h.runs()) == 1 and "forecast_agent" in set(h.summary()["agent"])
    assert not h.recent(limit=3).empty and len(h.run(ctx.ledger.query("SELECT run_id FROM agent_execution_logs")[0]["run_id"])) >= 4
