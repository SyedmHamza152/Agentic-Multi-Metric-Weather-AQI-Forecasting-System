import json

import pandas as pd
import pytest
import requests

from agentweather.agents.ledger import ForecastLedger
from phase4_helpers import FakeResp, FakeSession, NOW, make_ctx, make_forecast

KEY = "gsk_SECRET_TEST_KEY_123"
OK = FakeResp(200, "hello 42")


def run(session, key=KEY, enabled=True, validator=None):
    ctx = make_ctx(session=session, key=key, llm_enabled=enabled)
    res = ctx.llm.complete("report_agent", "sys", "user", "run1", validator)
    return res, ctx


def test_success_logs_call_without_key():
    s = FakeSession(OK)
    res, ctx = run(s)
    assert res.ok and res.text == "hello 42" and res.attempts == 1
    row = ctx.ledger.query("SELECT * FROM llm_calls")[0]
    assert row["status"] == "ok" and KEY not in json.dumps(row)
    assert s.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"      # sent, but never stored
    assert s.requests[0]["url"].endswith("/chat/completions")


def test_disabled_and_missing_key_make_no_request():
    s = FakeSession(OK)
    assert run(s, enabled=False)[0].status == "disabled"
    assert run(s, key=None)[0].status == "disabled"
    assert s.requests == []


def test_timeout_is_retried_then_reported():
    res, ctx = run(FakeSession(requests.exceptions.Timeout()))
    assert not res.ok and res.status == "timeout" and res.attempts == ctx.settings.llm.max_retries + 1


def test_transient_failure_then_success():
    res, _ = run(FakeSession(FakeResp(503), OK))
    assert res.ok and res.attempts == 2


def test_rate_limit_honours_retry_after():
    waits = []
    ctx = make_ctx(session=FakeSession(FakeResp(429, headers={"Retry-After": "7"}), OK))
    ctx.llm._sleep = waits.append
    assert ctx.llm.complete("a", "s", "u").ok
    assert waits == [7.0]


def test_rate_limit_exhausted():
    res, _ = run(FakeSession(FakeResp(429)))
    assert res.status == "rate_limited" and not res.ok


@pytest.mark.parametrize("code", [401, 403])
def test_auth_error_is_not_retried(code):
    s = FakeSession(FakeResp(code))
    res, _ = run(s)
    assert res.status == "auth_error" and len(s.requests) == 1


def test_other_4xx_not_retried_and_bad_body_invalid():
    s = FakeSession(FakeResp(400))
    assert run(s)[0].status == "http_error" and len(s.requests) == 1
    assert run(FakeSession(FakeResp(200, None)))[0].status == "invalid_response"


def test_validator_rejection_is_invalid_response_and_logged():
    res, ctx = run(FakeSession(OK), validator=lambda t: (False, "nope"))
    assert res.status == "invalid_response" and "nope" in res.error
    assert ctx.ledger.query("SELECT status FROM llm_calls")[0]["status"] == "invalid_response"


def test_error_text_never_contains_key():
    res, ctx = run(FakeSession(requests.exceptions.ConnectionError(f"boom {KEY}")))
    blob = json.dumps(ctx.ledger.query("SELECT * FROM llm_calls"))
    assert KEY not in blob and KEY not in res.error


def test_ledger_persists_and_is_append_only(tmp_path):
    path = tmp_path / "x" / "l.db"
    fc = {"generated_at_utc": NOW.isoformat(), "feature_timestamp_utc": NOW.isoformat(), "metrics": {
        "aqi": {"status": "ok", "unit": "US AQI", "model_name": "m", "model_version": 1, "model_family": "ridge",
                "values": [{"forecast_timestamp_utc": (NOW + pd.Timedelta(hours=i)).isoformat(), "horizon_hours": i, "value": 100.0 + i} for i in range(1, 4)]}}}
    a = ForecastLedger(path)
    assert a.add_forecast_run("r1", fc, "Lahore", NOW) == 3
    a.add_forecast_run("r2", fc, "Lahore", NOW)
    assert ForecastLedger(path).count("forecast_records") == 6


def test_drift_event_is_single_and_retraining_deduped():
    L = ForecastLedger(":memory:")
    e1 = L.record_drift("r1", "model", "aqi", {"x": 1}, {}, NOW)
    e2 = L.record_drift("r2", "model", "aqi", {"x": 2}, {}, NOW + pd.Timedelta(hours=1))
    assert e1["is_new"] and not e2["is_new"] and e2["seen_count"] == 2 and L.count("drift_events") == 1
    assert L.request_retraining("r1", e1["event_id"], "aqi", "why", NOW) is not None
    assert L.request_retraining("r2", e1["event_id"], "aqi", "why", NOW) is None
    assert L.count("retraining_requests") == 1
    with pytest.raises(ValueError):
        L.resolve_retraining("x", "bogus", "", NOW)


def test_notifier_discord_uses_content_field_and_never_raises():
    from agentweather.agents.context import Notifier
    session = FakeSession(FakeResp(204))
    n = Notifier(webhook_url="https://discord.com/api/webhooks/1/x", session=session)
    assert n.notify("r", "subject", "body") == "sent"
    assert session.requests[0]["json"] == {"content": "*subject*\nbody"}


def test_notifier_slack_uses_text_field():
    from agentweather.agents.context import Notifier
    session = FakeSession(FakeResp(200))
    n = Notifier(webhook_url="https://hooks.slack.com/services/x", session=session)
    assert n.notify("r", "subject", "body") == "sent"
    assert session.requests[0]["json"] == {"text": "*subject*\nbody"}


def test_notifier_webhook_failure_is_reported_not_raised():
    from agentweather.agents.context import Notifier
    n = Notifier(webhook_url="https://discord.com/api/webhooks/1/x",
                 session=FakeSession(FakeResp(400)))
    assert n.notify("r", "subject", "body") == "webhook_failed"
