"""Alert Agent: deterministic safety rules over the 24-hour forecast.

Rules and thresholds come from config/alert_rules.yaml. The LLM (optional, off by default) may only rephrase an
alert; it cannot create, remove or change one, and its text is rejected if it contains a number the alert does not.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agentweather.agents.alert_rules import SEVERITIES, SEVERITY_RANK, Rule
from agentweather.agents.context import AgentContext
from agentweather.agents.ledger import iso, new_id
from agentweather.agents.state import AgentState, now_of
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

ALERT_COLUMNS = ("alert_id", "run_id", "rule_id", "metric", "severity", "target_audience", "forecast_timestamp_utc",
                 "window_start_utc", "window_end_utc", "expected_value", "threshold", "unit", "comparison",
                 "explanation", "recommended_action", "llm_explanation", "model_name", "model_version", "is_new",
                 "created_at_utc")
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(text: str) -> List[float]:
    return [float(x) for x in NUMBER.findall(text or "")]


def only_known_numbers(text: str, allowed: List[float], tolerance: float = 0.51) -> Tuple[bool, str]:
    for n in numbers_in(text):
        if not any(abs(n - a) <= tolerance for a in allowed):
            return False, f"number {n:g} is not in the source data"
    return True, ""


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


def _breach_level(rule: Rule, audience: str, values: List[float]) -> Optional[Tuple[str, float]]:
    """Highest severity whose threshold is crossed by any forecast hour."""
    best = None
    for sev in SEVERITIES:
        thr = rule.levels[audience].get(sev)
        if thr is None:
            continue
        crossed = any(v >= thr for v in values) if rule.comparison == "gte" else any(v <= thr for v in values)
        if crossed:
            best = (sev, thr)
    return best


def evaluate_alerts(forecast: Dict[str, Any], ctx: AgentContext, run_id: str, now: pd.Timestamp) -> List[Dict[str, Any]]:
    cfg = ctx.settings.agents
    tz = ctx.settings.forecast.display_timezone
    alerts: List[Dict[str, Any]] = []
    for rule in ctx.rules.rules:
        f = forecast["metrics"].get(rule.metric)
        if not f or f["status"] != "ok":
            continue                                       # no forecast, no alert: nothing is assumed
        vals = f["values"]
        series = [v["value"] for v in vals]
        for audience in rule.levels:
            hit = _breach_level(rule, audience, series)
            if hit is None:
                continue
            sev, thr = hit
            breach = [v for v in vals if (v["value"] >= thr if rule.comparison == "gte" else v["value"] <= thr)]
            peak = max(breach, key=lambda v: v["value"]) if rule.comparison == "gte" else min(breach, key=lambda v: v["value"])
            local = pd.Timestamp(peak["forecast_timestamp_utc"]).tz_convert(tz)
            explanation = rule.explanation.format(value=_fmt(peak["value"]), threshold=_fmt(thr), unit=rule.unit,
                                                  time=local.strftime("%H:%M PKT %d %b"))
            prev = ctx.ledger.last_alert(rule.id, audience, now - pd.Timedelta(hours=cfg.report_cooldown_hours))
            is_new = prev is None or SEVERITY_RANK[prev["severity"]] < SEVERITY_RANK[sev]
            alerts.append({
                "alert_id": new_id(), "run_id": run_id, "rule_id": rule.id, "metric": rule.metric, "severity": sev,
                "target_audience": audience, "forecast_timestamp_utc": peak["forecast_timestamp_utc"],
                "window_start_utc": breach[0]["forecast_timestamp_utc"], "window_end_utc": breach[-1]["forecast_timestamp_utc"],
                "expected_value": float(peak["value"]), "threshold": float(thr), "unit": rule.unit,
                "comparison": rule.comparison, "explanation": explanation, "recommended_action": rule.actions[audience],
                "llm_explanation": None, "model_name": f.get("model_name"), "model_version": f.get("model_version"),
                "is_new": int(is_new), "created_at_utc": iso(now)})
    return alerts


def _llm_rephrase(alert: Dict[str, Any], ctx: AgentContext, run_id: str) -> Optional[str]:
    allowed = [alert["expected_value"], alert["threshold"]] + numbers_in(alert["explanation"])
    system = ("You rewrite weather safety alerts for the public in plain English. Use ONLY the facts given. Never change, "
              "add or remove numbers, thresholds or severity. Two sentences at most. This is a forecast, not an observation.")
    user = (f"Alert: {alert['explanation']} Severity: {alert['severity']}. Audience: {alert['target_audience']}. "
            f"Recommended action: {alert['recommended_action']}")
    res = ctx.llm.complete("alert_agent", system, user, run_id, lambda t: only_known_numbers(t, allowed))
    return res.text if res.ok else None


def run_alert_agent(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    now = now_of(state)
    alerts = evaluate_alerts(state["forecast"], ctx, state["run_id"], now)
    if ctx.settings.agents.llm_explain_alerts:
        for a in alerts:
            if a["is_new"] and SEVERITY_RANK[a["severity"]] >= SEVERITY_RANK["medium"]:
                a["llm_explanation"] = _llm_rephrase(a, ctx, state["run_id"])
    ctx.ledger.add_alerts([{k: a[k] for k in ALERT_COLUMNS} for a in alerts])
    new = [a for a in alerts if a["is_new"]]
    requested, reason = decide_report(state, ctx, new, now)
    logger.info("alerts: %d active, %d new; report requested: %s %s", len(alerts), len(new), requested, reason)
    return {"alerts": alerts, "new_alerts": new, "report_requested": requested, "report_reason": reason,
            "_outputs": {"alerts": len(alerts), "new_alerts": len(new), "report_reason": reason}}


def decide_report(state: AgentState, ctx: AgentContext, new_alerts: List[Dict[str, Any]],
                  now: pd.Timestamp) -> Tuple[bool, str]:
    """A report is written once per local day (after the configured hour) and after a new significant alert."""
    if not state.get("forecast_run_ok"):
        return False, "no forecast available"
    cfg = ctx.settings.agents
    tz = ctx.settings.forecast.display_timezone
    local = now.tz_convert(tz)
    if local.hour >= cfg.daily_report_hour_local:
        midnight = local.normalize().tz_convert("UTC")
        last_daily = ctx.ledger.last_report("daily")
        if last_daily is None or pd.Timestamp(last_daily["created_at_utc"]) < midnight:
            return True, "daily"
    significant = SEVERITY_RANK[cfg.significant_severity]
    if any(SEVERITY_RANK[a["severity"]] >= significant for a in new_alerts):
        last = ctx.ledger.last_report()
        if last is None or now - pd.Timestamp(last["created_at_utc"]) >= pd.Timedelta(hours=cfg.report_cooldown_hours):
            return True, "alert_update"
    return False, ""
