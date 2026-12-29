"""Inspect what the agents did: runs, per-agent durations and statuses, LLM calls, drift events, retraining requests.

    python -m agentweather.observability.history --limit 20
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

from agentweather.agents.ledger import ForecastLedger


class ExecutionHistory:
    def __init__(self, ledger: ForecastLedger) -> None:
        self.ledger = ledger

    def recent(self, limit: int = 50, agent: Optional[str] = None, status: Optional[str] = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM agent_execution_logs WHERE 1=1", []
        if agent:
            sql, params = sql + " AND agent=?", params + [agent]
        if status:
            sql, params = sql + " AND status=?", params + [status]
        return pd.DataFrame(self.ledger.query(sql + " ORDER BY started_at_utc DESC LIMIT ?", params + [limit]))

    def run(self, run_id: str) -> pd.DataFrame:
        return pd.DataFrame(self.ledger.query("SELECT * FROM agent_execution_logs WHERE run_id=? ORDER BY started_at_utc", [run_id]))

    def runs(self, limit: int = 20) -> pd.DataFrame:
        return pd.DataFrame(self.ledger.query(
            "SELECT run_id, started_at_utc, ended_at_utc, status, duration_ms FROM agent_execution_logs "
            "WHERE agent='workflow' ORDER BY started_at_utc DESC LIMIT ?", [limit]))

    def llm_calls(self, limit: int = 50, status: Optional[str] = None) -> pd.DataFrame:
        sql, params = "SELECT call_id, run_id, agent, timestamp_utc, model, latency_ms, status, error, attempts FROM llm_calls", []
        if status:
            sql, params = sql + " WHERE status=?", [status]
        return pd.DataFrame(self.ledger.query(sql + " ORDER BY timestamp_utc DESC LIMIT ?", params + [limit]))

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.ledger.query(
            "SELECT agent, COUNT(*) AS executions, SUM(status='failed') AS failures, ROUND(AVG(duration_ms),1) AS avg_ms, "
            "MAX(ended_at_utc) AS last_run FROM agent_execution_logs GROUP BY agent ORDER BY agent"))

    def drift_events(self, status: Optional[str] = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM drift_events", []
        if status:
            sql, params = sql + " WHERE status=?", [status]
        return pd.DataFrame(self.ledger.query(sql + " ORDER BY detected_at_utc DESC", params))

    def retraining_requests(self) -> pd.DataFrame:
        return pd.DataFrame(self.ledger.query("SELECT * FROM retraining_requests ORDER BY requested_at_utc DESC"))


def main(argv: Optional[List[str]] = None) -> int:
    from agentweather.config.settings import load_settings
    p = argparse.ArgumentParser(description="Inspect AgentWeather agent history")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--run-id")
    args = p.parse_args(argv)
    s = load_settings()
    from pathlib import Path
    path = Path(s.agents.ledger_path)
    h = ExecutionHistory(ForecastLedger(path if path.is_absolute() else s.project_root / path))
    pd.set_option("display.width", 200, "display.max_columns", 20)
    if args.run_id:
        print(h.run(args.run_id)[["agent", "status", "attempt", "duration_ms", "llm_calls", "error"]].to_string(index=False))
        return 0
    for title, df in (("Recent runs", h.runs(args.limit)), ("Per-agent summary", h.summary()),
                      ("Open drift events", h.drift_events("open")), ("Retraining requests", h.retraining_requests())):
        print(f"\n== {title} ==\n{df.to_string(index=False) if not df.empty else '(none)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
