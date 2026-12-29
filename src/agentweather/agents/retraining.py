"""Controlled, auditable retraining requests.

The Drift Agent never starts training. This step records a request in the ledger (one per unresolved problem per
metric) and notifies the team. A person (or the manual `retrain` GitHub workflow) runs the training pipeline and then
marks the request completed with `agent_pipeline --resolve-retraining`, which also closes the linked drift events.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from agentweather.agents.context import AgentContext
from agentweather.agents.state import AgentState, now_of
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)


def run_retraining_requests(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    now, cfg, run_id = now_of(state), ctx.settings.agents.drift, state["run_id"]
    created: List[Dict[str, Any]] = []
    for ev in state.get("drift_events", []):
        reason = f"{ev['kind']} drift on '{ev['metric']}' (model v{ev.get('model_version')}, event {ev['event_id'][:8]})"
        if ev["kind"] in cfg.request_retraining_on:
            req = ctx.ledger.request_retraining(run_id, ev["event_id"], ev["metric"], reason, now)
            if req:
                created.append(req)
                ctx.notifier.notify(run_id, f"Retraining requested: {ev['metric']}",
                                    f"{reason}. Request {req['request_id'][:8]} is pending; run the retrain workflow to approve it.")
                continue
        if ev["is_new"]:
            ctx.notifier.notify(run_id, f"Drift detected: {ev['metric']}", reason)
    return {"retraining_requests": created, "_outputs": {"new_requests": len(created)}}


def resolve_pending(ledger, status: str, note: str, now: pd.Timestamp) -> int:
    """Close pending requests (and their drift events) after training was done or rejected."""
    pending = ledger.pending_retraining()
    for req in pending:
        ledger.resolve_retraining(req["request_id"], status, note, now)
        if status == "completed":                         # every open drift event of that metric was about the old model
            for ev in ledger.query("SELECT event_id FROM drift_events WHERE metric=? AND status='open'", [req["metric"]]):
                ledger.resolve_drift(ev["event_id"], f"resolved by retraining: {note}", now)
    return len(pending)
