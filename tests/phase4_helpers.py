"""Fakes for Phase 4 tests: no network, no paid LLM, no real models."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agentweather.agents.alert_rules import load_alert_rules
from agentweather.agents.context import AgentContext, Notifier
from agentweather.agents.ledger import ForecastLedger
from agentweather.config.settings import load_settings
from agentweather.forecasting.service import ForecastResult, MetricForecast
from agentweather.llm.service import LLMService
from agentweather.registry.local_registry import RegisteredModel
from agentweather.registry.metadata import ModelMetadata
from phase3_helpers import synthetic_table

ROOT = Path(__file__).resolve().parents[1]
NOW = pd.Timestamp("2026-01-20 05:30", tz="UTC")       # 10:30 PKT: after the 07:00 daily report hour


class FakeResp:
    def __init__(self, status=200, content=None, headers=None):
        self.status_code, self.headers = status, headers or {}
        self._content = content

    def json(self):
        if self._content is None:
            raise ValueError("no json")
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    """Plays back a list of responses or exceptions; records every request."""
    def __init__(self, *items):
        self.items, self.requests = list(items), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "headers": headers})
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item


class FakeRegistry:
    def __init__(self, entries=None):
        self.entries = entries or {}

    def get_latest(self, name):
        return self.entries.get(name)


def registered(metric, table, rmse=10.0, version=1):
    ref = table.dropna(how="all")
    meta = ModelMetadata(
        model_name=f"agentweather_{metric}", target_metric=metric, model_family="ridge", horizons=list(range(1, 25)),
        feature_columns=[c for c in table.columns if not c.startswith("target_") and table[c].dtype.kind == "f"][:12],
        feature_schema={}, validation_metrics={"rmse": rmse, "mae": rmse * 0.8, "brier": 0.1, "mae_deg": 20.0},
        data_window_utc={"train_start": table.index[0].isoformat(), "train_end": table.index[400].isoformat()})
    return RegisteredModel(f"agentweather_{metric}", version, meta, "/nonexistent")


def make_forecast(values, metric="aqi", unit="US AQI", now=NOW, status="ok"):
    start = now.floor("h") + pd.Timedelta(hours=1)
    vals = [{"forecast_timestamp_utc": start + pd.Timedelta(hours=i), "horizon_hours": i + 1,
             "forecast_timestamp_pkt": "", "value": float(v)} for i, v in enumerate(values)]
    return ForecastResult("Lahore", now, now.floor("h"), {metric: MetricForecast(
        metric, status, "" if status == "ok" else "no model", unit, f"agentweather_{metric}", 1, "ridge",
        vals if status == "ok" else [], 0)})


def make_ctx(session=None, key="test-key", llm_enabled=True, ledger=None, table=None, registry=None, **agent_over):
    s = load_settings()
    agents = dataclasses.replace(s.agents, retry_wait_seconds=0, refresh_features=False, **agent_over)
    s = dataclasses.replace(s, llm=dataclasses.replace(s.llm, enabled=llm_enabled, backoff_seconds=0), agents=agents)
    ledger = ledger or ForecastLedger(":memory:")
    table = table if table is not None else synthetic_table(500)
    llm = LLMService(s.llm, key, ledger, session=session or FakeSession(FakeResp(500)), sleep=lambda x: None)
    return AgentContext(settings=s, ledger=ledger, registry=registry or FakeRegistry(), table_provider=lambda: table,
                        llm=llm, notifier=Notifier(ledger, None), rules=load_alert_rules(ROOT / "config" / "alert_rules.yaml"),
                        sleep=lambda x: None)
