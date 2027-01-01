"""Forecast Ledger: persistent, append-only history in SQLite (standard library, no server needed).

Tables: forecast_records, alert_records, weather_reports, drift_events, retraining_requests,
agent_execution_logs, llm_calls, notifications. Every row has a unique id and UTC timestamps; nothing is deleted,
so the whole history can be audited. Only drift_events / retraining_requests change status over time.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast_records(record_id TEXT PRIMARY KEY, run_id TEXT, city TEXT, metric TEXT,
  generated_at_utc TEXT, feature_timestamp_utc TEXT, forecast_timestamp_utc TEXT, horizon_hours INTEGER, value REAL,
  unit TEXT, model_name TEXT, model_version INTEGER, model_family TEXT, provenance TEXT, created_at_utc TEXT);
CREATE INDEX IF NOT EXISTS ix_forecast_metric_ts ON forecast_records(metric, forecast_timestamp_utc);
CREATE TABLE IF NOT EXISTS alert_records(alert_id TEXT PRIMARY KEY, run_id TEXT, rule_id TEXT, metric TEXT,
  severity TEXT, target_audience TEXT, forecast_timestamp_utc TEXT, window_start_utc TEXT, window_end_utc TEXT,
  expected_value REAL, threshold REAL, unit TEXT, comparison TEXT, explanation TEXT, recommended_action TEXT,
  llm_explanation TEXT, model_name TEXT, model_version INTEGER, is_new INTEGER, created_at_utc TEXT);
CREATE INDEX IF NOT EXISTS ix_alert_rule ON alert_records(rule_id, target_audience, created_at_utc);
CREATE TABLE IF NOT EXISTS weather_reports(report_id TEXT PRIMARY KEY, run_id TEXT, kind TEXT, created_at_utc TEXT,
  generated_by TEXT, model TEXT, headline TEXT, body TEXT, advice TEXT, facts_json TEXT, alert_ids_json TEXT,
  forecast_generated_at_utc TEXT, fallback_reason TEXT, llm_call_id TEXT);
CREATE TABLE IF NOT EXISTS drift_events(event_id TEXT PRIMARY KEY, kind TEXT, metric TEXT, status TEXT,
  detected_at_utc TEXT, last_seen_utc TEXT, seen_count INTEGER, scores_json TEXT, thresholds_json TEXT, run_id TEXT,
  resolved_at_utc TEXT, resolution_note TEXT);
CREATE TABLE IF NOT EXISTS retraining_requests(request_id TEXT PRIMARY KEY, drift_event_id TEXT, metric TEXT,
  status TEXT, reason TEXT, requested_at_utc TEXT, run_id TEXT, resolved_at_utc TEXT, resolution_note TEXT);
CREATE TABLE IF NOT EXISTS agent_execution_logs(log_id TEXT PRIMARY KEY, run_id TEXT, agent TEXT, started_at_utc TEXT,
  ended_at_utc TEXT, duration_ms INTEGER, status TEXT, attempt INTEGER, inputs_json TEXT, outputs_json TEXT,
  error TEXT, llm_calls INTEGER);
CREATE INDEX IF NOT EXISTS ix_exec_run ON agent_execution_logs(run_id);
CREATE TABLE IF NOT EXISTS llm_calls(call_id TEXT PRIMARY KEY, run_id TEXT, agent TEXT, timestamp_utc TEXT, model TEXT,
  prompt TEXT, response TEXT, latency_ms INTEGER, status TEXT, error TEXT, attempts INTEGER);
CREATE TABLE IF NOT EXISTS notifications(notification_id TEXT PRIMARY KEY, run_id TEXT, created_at_utc TEXT,
  channel TEXT, subject TEXT, body TEXT, status TEXT, error TEXT);
"""


def new_id() -> str:
    return uuid.uuid4().hex


def iso(ts: Any) -> Optional[str]:
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return None
    t = pd.Timestamp(ts)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).isoformat()


class ForecastLedger:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._memory = sqlite3.connect(":memory:") if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(forecast_records)")}
            if "provenance" not in cols:                      # migrate pre-provenance databases
                c.execute("ALTER TABLE forecast_records ADD COLUMN provenance TEXT DEFAULT 'operational'")

    @contextmanager
    def _conn(self):
        conn = self._memory or sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if self._memory is None:
                conn.close()

    # ---- generic helpers ----
    def _insert(self, table: str, row: Dict[str, Any]) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._conn() as c:
            c.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))

    def _insert_many(self, table: str, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0])
        with self._conn() as c:
            c.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                          [[r[k] for k in cols] for r in rows])

    def query(self, sql: str, params: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, list(params)).fetchall()]

    def count(self, table: str) -> int:
        return self.query(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]

    # ---- forecasts ----
    def add_forecast_run(self, run_id: str, forecast: Dict[str, Any], city: str, now: pd.Timestamp) -> int:
        rows = []
        for metric, f in forecast.get("metrics", {}).items():
            if f.get("status") != "ok":
                continue
            for v in f["values"]:
                rows.append({"record_id": new_id(), "run_id": run_id, "city": city, "metric": metric,
                             "generated_at_utc": forecast["generated_at_utc"],
                             "feature_timestamp_utc": forecast.get("feature_timestamp_utc"),
                             "forecast_timestamp_utc": v["forecast_timestamp_utc"], "horizon_hours": v["horizon_hours"],
                             "value": v["value"], "unit": f.get("unit"), "model_name": f.get("model_name"),
                             "model_version": f.get("model_version"), "model_family": f.get("model_family"),
                             "provenance": forecast.get("provenance", "operational"),
                             "created_at_utc": iso(now)})
        self._insert_many("forecast_records", rows)
        return len(rows)

    def forecasts_between(self, metric: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        rows = self.query("SELECT * FROM forecast_records WHERE metric=? AND forecast_timestamp_utc>=? "
                          "AND forecast_timestamp_utc<=? ORDER BY forecast_timestamp_utc", [metric, iso(start), iso(end)])
        df = pd.DataFrame(rows)
        if not df.empty:
            df["forecast_timestamp_utc"] = pd.to_datetime(df["forecast_timestamp_utc"], utc=True)
        return df

    # ---- alerts ----
    def add_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        self._insert_many("alert_records", [{**a, "is_new": int(a.get("is_new", 0))} for a in alerts])

    def last_alert(self, rule_id: str, audience: str, since: pd.Timestamp) -> Optional[Dict[str, Any]]:
        rows = self.query("SELECT * FROM alert_records WHERE rule_id=? AND target_audience=? AND created_at_utc>=? "
                          "ORDER BY created_at_utc DESC LIMIT 1", [rule_id, audience, iso(since)])
        return rows[0] if rows else None

    # ---- reports ----
    def add_report(self, report: Dict[str, Any]) -> None:
        self._insert("weather_reports", report)

    def last_report(self, kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
        sql, params = "SELECT * FROM weather_reports", []
        if kind:
            sql, params = sql + " WHERE kind=?", [kind]
        rows = self.query(sql + " ORDER BY created_at_utc DESC LIMIT 1", params)
        return rows[0] if rows else None

    # ---- drift and retraining ----
    def open_drift_event(self, kind: str, metric: str) -> Optional[Dict[str, Any]]:
        rows = self.query("SELECT * FROM drift_events WHERE kind=? AND metric=? AND status='open' LIMIT 1", [kind, metric])
        return rows[0] if rows else None

    def record_drift(self, run_id: str, kind: str, metric: str, scores: Dict, thresholds: Dict,
                     now: pd.Timestamp) -> Dict[str, Any]:
        """Open a new event, or touch the existing unresolved one (so one problem is ONE event)."""
        existing = self.open_drift_event(kind, metric)
        if existing:
            with self._conn() as c:
                c.execute("UPDATE drift_events SET last_seen_utc=?, seen_count=seen_count+1, scores_json=? WHERE event_id=?",
                          [iso(now), json.dumps(scores, default=str), existing["event_id"]])
            return {**existing, "is_new": False, "seen_count": existing["seen_count"] + 1}
        row = {"event_id": new_id(), "kind": kind, "metric": metric, "status": "open", "detected_at_utc": iso(now),
               "last_seen_utc": iso(now), "seen_count": 1, "scores_json": json.dumps(scores, default=str),
               "thresholds_json": json.dumps(thresholds, default=str), "run_id": run_id,
               "resolved_at_utc": None, "resolution_note": None}
        self._insert("drift_events", row)
        return {**row, "is_new": True}

    def resolve_drift(self, event_id: str, note: str, now: pd.Timestamp) -> None:
        with self._conn() as c:
            c.execute("UPDATE drift_events SET status='resolved', resolved_at_utc=?, resolution_note=? WHERE event_id=?",
                      [iso(now), note, event_id])

    def pending_retraining(self, metric: Optional[str] = None) -> List[Dict[str, Any]]:
        sql, p = "SELECT * FROM retraining_requests WHERE status='pending'", []
        if metric:
            sql, p = sql + " AND metric=?", [metric]
        return self.query(sql + " ORDER BY requested_at_utc", p)

    def request_retraining(self, run_id: str, drift_event_id: str, metric: str, reason: str,
                           now: pd.Timestamp) -> Optional[Dict[str, Any]]:
        """Create a request unless one is already pending for this metric (no repeats for the same unresolved problem)."""
        if self.pending_retraining(metric):
            return None
        row = {"request_id": new_id(), "drift_event_id": drift_event_id, "metric": metric, "status": "pending",
               "reason": reason, "requested_at_utc": iso(now), "run_id": run_id, "resolved_at_utc": None,
               "resolution_note": None}
        self._insert("retraining_requests", row)
        return row

    def resolve_retraining(self, request_id: str, status: str, note: str, now: pd.Timestamp) -> None:
        if status not in ("completed", "rejected", "failed"):
            raise ValueError("status must be completed, rejected or failed")
        with self._conn() as c:
            c.execute("UPDATE retraining_requests SET status=?, resolved_at_utc=?, resolution_note=? WHERE request_id=?",
                      [status, iso(now), note, request_id])

    # ---- observability ----
    def log_execution(self, row: Dict[str, Any]) -> None:
        self._insert("agent_execution_logs", row)

    def log_llm_call(self, row: Dict[str, Any]) -> None:
        self._insert("llm_calls", row)

    def add_notification(self, row: Dict[str, Any]) -> None:
        self._insert("notifications", row)
