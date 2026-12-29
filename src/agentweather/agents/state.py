"""Shared typed state passed between all four agents (one connected workflow, not four chatbots)."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd


class AgentState(TypedDict, total=False):
    run_id: str
    trigger: str                          # "hourly" | "manual" | "daily"
    now_utc: str                          # ISO time the run treats as "now"
    data_ready: bool
    observations: Dict[str, Dict[str, Any]]   # latest OBSERVED values (never forecasts)
    feature_ref: Dict[str, Any]           # which feature rows the forecast used
    forecast: Dict[str, Any]              # serialised ForecastResult
    forecast_run_ok: bool
    alerts: List[Dict[str, Any]]          # all currently triggered alerts
    new_alerts: List[Dict[str, Any]]      # alerts that are new or escalated since the last run
    report_requested: bool
    report_reason: str
    report: Optional[Dict[str, Any]]
    drift: Optional[Dict[str, Any]]
    drift_events: List[Dict[str, Any]]
    retraining_requests: List[Dict[str, Any]]
    agent_status: Dict[str, str]          # agent name -> ok | skipped | failed | degraded
    errors: List[Dict[str, Any]]
    timestamps: Dict[str, str]


def new_run_id() -> str:
    return uuid.uuid4().hex[:16]


def initial_state(now: pd.Timestamp, trigger: str = "hourly", run_id: Optional[str] = None) -> AgentState:
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    return AgentState(run_id=run_id or new_run_id(), trigger=trigger, now_utc=now.isoformat(), data_ready=False,
                      observations={}, feature_ref={}, forecast={}, forecast_run_ok=False, alerts=[], new_alerts=[],
                      report_requested=False, report_reason="", report=None, drift=None, drift_events=[],
                      retraining_requests=[], agent_status={}, errors=[], timestamps={"started_at_utc": now.isoformat()})


def now_of(state: AgentState) -> pd.Timestamp:
    return pd.Timestamp(state["now_utc"])
