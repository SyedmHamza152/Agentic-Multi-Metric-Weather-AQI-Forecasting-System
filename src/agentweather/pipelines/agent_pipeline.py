"""Phase 4 entry point: run the agent workflow once (forecast -> alerts -> report -> drift -> retraining requests).

    python -m agentweather.pipelines.agent_pipeline                      # LangGraph workflow, refresh features first
    python -m agentweather.pipelines.agent_pipeline --sequential --no-refresh
    python -m agentweather.pipelines.agent_pipeline --resolve-retraining completed --note "retrained 2026-12-20"
    python -m agentweather.pipelines.agent_pipeline --history
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from agentweather.agents.alert_rules import load_alert_rules
from agentweather.agents.context import AgentContext, Notifier
from agentweather.agents.graph import run_workflow
from agentweather.agents.ledger import ForecastLedger
from agentweather.agents.retraining import resolve_pending
from agentweather.agents.state import initial_state
from agentweather.config.settings import Settings, load_settings
from agentweather.llm.service import LLMService
from agentweather.models.data import load_training_table
from agentweather.pipelines.feature_pipeline import run_feature_pipeline
from agentweather.registry.factory import get_registry
from agentweather.store import CSVStore, get_store
from agentweather.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


def _path(settings: Settings, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else settings.project_root / q


def build_context(settings: Settings) -> AgentContext:
    ledger = ForecastLedger(_path(settings, settings.agents.ledger_path))
    raw = CSVStore(settings.storage.raw_dir)
    processed = get_store(settings) if settings.storage.backend == "hopsworks" else CSVStore(settings.storage.processed_dir)
    llm = LLMService(settings.llm, settings.groq_api_key, ledger)
    return AgentContext(
        settings=settings, ledger=ledger, registry=get_registry(settings),
        table_provider=lambda: load_training_table(processed), llm=llm,
        notifier=Notifier(ledger, settings.notify_webhook_url), rules=load_alert_rules(_path(settings, settings.agents.alert_rules_path)),
        forecast_store=processed if settings.storage.backend == "hopsworks" else None,
        refresh_features=lambda: run_feature_pipeline(settings, raw, [processed]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather Phase 4 agent workflow")
    p.add_argument("--trigger", default="hourly", choices=["hourly", "daily", "manual"])
    p.add_argument("--sequential", action="store_true", help="run without the langgraph package (same nodes and routing)")
    p.add_argument("--no-refresh", action="store_true", help="do not rebuild features before forecasting")
    p.add_argument("--resolve-retraining", choices=["completed", "rejected", "failed"])
    p.add_argument("--note", default="")
    p.add_argument("--history", action="store_true")
    args = p.parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    if args.history:
        from agentweather.observability.history import main as history_main
        return history_main([])
    if args.no_refresh:
        settings = dataclasses.replace(settings, agents=dataclasses.replace(settings.agents, refresh_features=False))
    ctx = build_context(settings)
    now = pd.Timestamp.now(tz="UTC")
    if args.resolve_retraining:
        n = resolve_pending(ctx.ledger, args.resolve_retraining, args.note or "resolved from CLI", now)
        logger.info("%d retraining request(s) marked %s", n, args.resolve_retraining)
        return 0
    state = run_workflow(ctx, initial_state(now, args.trigger), use_langgraph=not args.sequential)
    statuses = state["agent_status"]
    in_actions = bool(os.environ.get("GITHUB_ACTIONS"))
    for agent, status in statuses.items():
        logger.info("%-22s %s", agent, status)
        if in_actions and status == "failed":
            print(f"::error::agent '{agent}' failed")
        elif in_actions and status in ("degraded", "no_forecast"):
            print(f"::warning::agent '{agent}' finished as '{status}'")
    for err in state.get("errors", []):
        logger.error("%s failed: %s", err["agent"], err["error"])
        if in_actions:
            print(f"::error::{err['agent']}: {err['error']}")
    # A failed agent must not look like a green run; degraded/no_forecast are expected states.
    agent_failed = any(s == "failed" for s in statuses.values())
    return 1 if statuses.get("workflow") == "failed" or agent_failed else 0


if __name__ == "__main__":
    sys.exit(main())
