"""Node instrumentation, routing and the sequential runner.

Every agent runs inside `make_node`, which records start/end/duration/status/inputs/outputs/errors/LLM calls in the
ledger and retries ONLY transient failures (network, storage) a bounded number of times. A failing agent never crashes
the run: the error is recorded and the routers send the workflow on to whatever can still run.
The routers are plain functions shared by the LangGraph graph (graph.py) and the sequential runner here.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, Optional

import pandas as pd

from agentweather.agents.alert_agent import run_alert_agent
from agentweather.agents.context import AgentContext
from agentweather.agents.drift_agent import run_drift_agent
from agentweather.agents.forecast_agent import prepare_data, run_forecast_agent
from agentweather.agents.ledger import iso, new_id
from agentweather.agents.report_agent import run_report_agent
from agentweather.agents.retraining import run_retraining_requests
from agentweather.agents.state import AgentState
from agentweather.utils.exceptions import APIError, StorageError
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)
END = "__end__"
TRANSIENT = (OSError, TimeoutError, ConnectionError, StorageError, APIError)
AGENT_LABEL = {"prepare_data": "data_preparation", "forecast": "forecast_agent", "alert": "alert_agent",
               "report": "weather_report_agent", "drift": "drift_agent", "retrain": "retraining_requests",
               "finalize": "workflow"}


# ---------------- routing (shared by LangGraph and the sequential runner) ----------------
def route_after_prepare(state: AgentState) -> str:
    return "forecast" if state.get("data_ready") else "finalize"


def route_after_forecast(state: AgentState) -> str:
    return "alert" if state.get("forecast_run_ok") else "drift"       # drift can still judge past forecasts


def route_after_alert(state: AgentState) -> str:
    return "report" if state.get("report_requested") else "drift"


def route_after_report(state: AgentState) -> str:
    return "drift"


def route_after_drift(state: AgentState) -> str:
    return "retrain" if state.get("drift_events") else "finalize"


def route_after_retrain(state: AgentState) -> str:
    return "finalize"


ROUTES: Dict[str, Callable[[AgentState], str]] = {
    "prepare_data": route_after_prepare, "forecast": route_after_forecast, "alert": route_after_alert,
    "report": route_after_report, "drift": route_after_drift, "retrain": route_after_retrain,
}
ROUTE_TARGETS = {"prepare_data": ("forecast", "finalize"), "forecast": ("alert", "drift"), "alert": ("report", "drift"),
                 "report": ("drift",), "drift": ("retrain", "finalize"), "retrain": ("finalize",)}


def _refs(state: AgentState) -> Dict[str, Any]:
    """Small, JSON-safe pointers to what a node is reading (not the data itself)."""
    return {"run_id": state.get("run_id"), "now_utc": state.get("now_utc"), "trigger": state.get("trigger"),
            "feature_ref": state.get("feature_ref"), "forecast_generated_at": (state.get("forecast") or {}).get("generated_at_utc"),
            "n_alerts": len(state.get("alerts", [])), "report_requested": state.get("report_requested"),
            "n_drift_events": len(state.get("drift_events", []))}


def make_node(name: str, fn: Callable[[AgentState, AgentContext], Dict[str, Any]], ctx: AgentContext):
    agent = AGENT_LABEL[name]
    cfg = ctx.settings.agents

    def node(state: AgentState) -> Dict[str, Any]:
        errors = list(state.get("errors", []))
        status_map = dict(state.get("agent_status", {}))
        llm_before = ctx.llm.calls_made
        update: Dict[str, Any] = {}
        status, outputs = "failed", {}
        for attempt in range(1, cfg.max_retries + 2):
            started = pd.Timestamp.now(tz="UTC")
            t0 = time.monotonic()
            error_text, transient = "", False
            try:
                update = dict(fn(state, ctx))
                status = update.pop("_status", "ok")
                outputs = update.pop("_outputs", {})
            except Exception as exc:
                error_text, transient = f"{type(exc).__name__}: {exc}", isinstance(exc, TRANSIENT)
                status, update, outputs = "failed", {}, {}
                logger.error("%s attempt %d failed: %s", agent, attempt, error_text)
            ctx.ledger.log_execution({
                "log_id": new_id(), "run_id": state["run_id"], "agent": agent, "started_at_utc": iso(started),
                "ended_at_utc": iso(pd.Timestamp.now(tz="UTC")), "duration_ms": int((time.monotonic() - t0) * 1000),
                "status": status, "attempt": attempt, "inputs_json": json.dumps(_refs(state), default=str),
                "outputs_json": json.dumps(outputs, default=str), "error": error_text or None,
                "llm_calls": ctx.llm.calls_made - llm_before})
            if status != "failed":
                break
            if not (transient and attempt <= cfg.max_retries):
                break
            ctx.sleep(cfg.retry_wait_seconds * attempt)
        if status == "failed" and error_text:
            errors.append({"agent": agent, "error": error_text, "attempts": attempt, "at_utc": iso(pd.Timestamp.now(tz="UTC"))})
        status_map.update(update.pop("agent_status", {}))
        if agent != "workflow":
            status_map[agent] = status
        return {**update, "agent_status": status_map, "errors": errors}
    return node


def finalize(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    status = dict(state.get("agent_status", {}))
    for key in ("forecast_agent", "alert_agent", "weather_report_agent", "drift_agent", "retraining_requests"):
        status.setdefault(key, "skipped")
    failed = [a for a, s in status.items() if s == "failed"]
    overall = "failed" if not state.get("data_ready") else ("degraded" if failed or any(s in ("degraded", "no_forecast") for s in status.values()) else "ok")
    ts = {**state.get("timestamps", {}), "finished_at_utc": iso(pd.Timestamp.now(tz="UTC"))}
    return {"agent_status": {**status, "workflow": overall}, "timestamps": ts,
            "_status": overall, "_outputs": {"agent_status": status, "errors": len(state.get("errors", []))}}


def build_nodes(ctx: AgentContext) -> Dict[str, Callable[[AgentState], Dict[str, Any]]]:
    fns = {"prepare_data": prepare_data, "forecast": run_forecast_agent, "alert": run_alert_agent,
           "report": run_report_agent, "drift": run_drift_agent, "retrain": run_retraining_requests, "finalize": finalize}
    return {name: make_node(name, fn, ctx) for name, fn in fns.items()}


def run_sequential(ctx: AgentContext, state: AgentState) -> AgentState:
    """Same nodes and routers as the LangGraph graph, without the langgraph package."""
    nodes, current = build_nodes(ctx), "prepare_data"
    while current != END:
        state = {**state, **nodes[current](state)}
        current = ROUTES[current](state) if current in ROUTES else END
    return state
