"""Weather Report Agent: a short, news-style report grounded ONLY in the forecast and alert data.

Flow: facts (computed here, deterministic) -> structured prompt -> Groq -> strict validation -> report.
Validation rejects the LLM text if it is not the expected JSON, is too long, never says "forecast", or contains any
number that is not in the facts. On any problem (or no key, timeout, rate limit) the deterministic template is used,
and the report says which path produced it. Forecasts and observations are kept apart in the facts and the text.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agentweather.agents.alert_agent import numbers_in, only_known_numbers
from agentweather.agents.alert_rules import SEVERITY_RANK
from agentweather.agents.context import AgentContext
from agentweather.agents.ledger import iso, new_id
from agentweather.agents.state import AgentState, now_of
from agentweather.models.codecs import METRIC_UNITS
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

AQI_CATEGORIES = ((50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"), (200, "Unhealthy"),
                  (300, "Very Unhealthy"), (10**6, "Hazardous"))
LABELS = {"aqi": "US AQI", "temperature": "temperature", "precipitation": "rainfall", "rain_probability": "rain probability",
          "humidity": "humidity", "uv_index": "UV index", "wind_speed": "wind speed", "wind_direction": "wind direction"}
CONSTANT_NUMBERS = [24.0, 2.5, 10.0]       # "24 hours", "PM2.5", "PM10"
LIMITS = {"headline": 120, "body": 900, "advice": 500}


def aqi_category(v: float) -> str:
    return next(name for top, name in AQI_CATEGORIES if v <= top)


def _hour(ts: str, tz: str) -> str:
    return pd.Timestamp(ts).tz_convert(tz).strftime("%H:%M")


def build_facts(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    tz = ctx.settings.forecast.display_timezone
    now = now_of(state)
    fc = state["forecast"]
    metrics: Dict[str, Any] = {}
    for m, f in fc["metrics"].items():
        if f["status"] != "ok":
            continue
        vals = np.array([v["value"] for v in f["values"]], dtype=float)
        ts = [v["forecast_timestamp_utc"] for v in f["values"]]
        peak_i = int(vals.argmax()) if m != "wind_direction" else 0
        low_i = int(vals.argmin())
        first, last = float(vals[:6].mean()), float(vals[-6:].mean())
        trend = "rising" if last - first > 0.1 * max(abs(first), 1.0) else ("falling" if first - last > 0.1 * max(abs(first), 1.0) else "steady")
        entry = {"unit": f["unit"], "min": round(float(vals.min()), 1), "max": round(float(vals.max()), 1),
                 "mean": round(float(vals.mean()), 1), "trend_over_24h": trend,
                 "highest_at_local": _hour(ts[peak_i], tz), "lowest_at_local": _hour(ts[low_i], tz),
                 "first_hour_value": round(float(vals[0]), 1), "last_hour_value": round(float(vals[-1]), 1),
                 "model": f"{f['model_family']} v{f['model_version']}"}
        if m == "aqi":
            entry["max_category"] = aqi_category(float(vals.max()))
            entry["min_category"] = aqi_category(float(vals.min()))
        metrics[m] = entry
    obs = {m: {"value": round(o["value"], 1), "unit": METRIC_UNITS[m], "observed_at_local": _hour(o["observed_at_utc"], tz)}
           for m, o in state.get("observations", {}).items()}
    alerts = [{"metric": a["metric"], "severity": a["severity"], "audience": a["target_audience"],
               "expected_value": round(a["expected_value"], 1), "threshold": round(a["threshold"], 1), "unit": a["unit"],
               "peak_at_local": _hour(a["forecast_timestamp_utc"], tz), "action": a["recommended_action"]}
              for a in state.get("alerts", []) if SEVERITY_RANK[a["severity"]] >= SEVERITY_RANK["medium"]]
    unavailable = [LABELS[m] for m, f in fc["metrics"].items() if f["status"] != "ok"]
    return {"city": ctx.settings.city.name, "issued_at_local": now.tz_convert(tz).strftime("%Y-%m-%d %H:%M"),
            "horizon_hours": 24, "forecast": metrics, "latest_observations": obs, "alerts": alerts,
            "forecast_not_available_for": unavailable}


SYSTEM_PROMPT = (
    "You write short, factual weather and air-quality bulletins for the public in Lahore, Pakistan. Rules: use ONLY "
    "the facts in the user message; never invent or estimate a value; never use a number that is not in the facts "
    "(except 24 for the horizon); say 'forecast' or 'expected' for predictions and 'observed' only for values listed "
    "under latest_observations; do not mention metrics that are not provided; do not change alert severities or "
    "thresholds; keep times in local (PKT) as given. Return ONLY JSON with keys headline (max 120 chars), body "
    "(2-4 short sentences), advice (1-3 short sentences on health and outdoor activity)."
)


def build_prompt(facts: Dict[str, Any], kind: str) -> str:
    return (f"Bulletin type: {kind}. Facts (JSON):\n{json.dumps(facts, ensure_ascii=False, indent=1)}\n"
            "Write the bulletin as JSON now.")


def facts_numbers(facts: Any) -> List[float]:
    out: List[float] = []
    if isinstance(facts, dict):
        for v in facts.values():
            out += facts_numbers(v)
    elif isinstance(facts, list):
        for v in facts:
            out += facts_numbers(v)
    elif isinstance(facts, bool):
        pass
    elif isinstance(facts, (int, float)):
        out.append(float(facts))
    elif isinstance(facts, str):
        out += numbers_in(facts)
    return out


def parse_report_json(text: str) -> Optional[Dict[str, str]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        data = json.loads(cleaned)
    except ValueError:
        return None
    if not isinstance(data, dict) or any(not isinstance(data.get(k), str) or not data[k].strip() for k in LIMITS):
        return None
    return {k: data[k].strip() for k in LIMITS}


def make_validator(facts: Dict[str, Any]):
    allowed = facts_numbers(facts) + CONSTANT_NUMBERS

    def validate(text: str) -> Tuple[bool, str]:
        data = parse_report_json(text)
        if data is None:
            return False, "not the expected JSON (headline, body, advice)"
        for k, limit in LIMITS.items():
            if len(data[k]) > limit:
                return False, f"{k} longer than {limit} characters"
        full = " ".join(data.values())
        if not re.search(r"forecast|expected", full, re.I):
            return False, "does not mark values as forecasts"
        return only_known_numbers(full, allowed)
    return validate


def template_report(facts: Dict[str, Any]) -> Dict[str, str]:
    """Deterministic fallback: plain sentences built straight from the facts."""
    city, fc = facts["city"], facts["forecast"]
    parts: List[str] = []
    headline = f"{city}: forecast for the next 24 hours"
    if "aqi" in fc:
        a = fc["aqi"]
        headline = f"{city} air quality forecast: {a['max_category']} (US AQI up to {a['max']:.0f})"
        parts.append(f"US AQI is forecast between {a['min']:.0f} and {a['max']:.0f}, {a['trend_over_24h']} over the next "
                     f"24 hours, with the highest level expected around {a['highest_at_local']} PKT.")
    for m in ("temperature", "humidity", "wind_speed", "uv_index", "precipitation", "rain_probability"):
        if m in fc:
            e = fc[m]
            parts.append(f"The {LABELS[m]} is forecast to range from {e['min']:.1f} to {e['max']:.1f} {e['unit']}.")
    if facts["latest_observations"]:
        obs = ", ".join(f"{LABELS[m]} {o['value']:.1f} {o['unit']} at {o['observed_at_local']}" for m, o in facts["latest_observations"].items())
        parts.append(f"Latest observed: {obs}.")
    if facts["forecast_not_available_for"]:
        parts.append("No forecast is currently available for: " + ", ".join(facts["forecast_not_available_for"]) + ".")
    advice = []
    for a in facts["alerts"][:3]:
        advice.append(f"{a['audience'].replace('_', ' ').capitalize()}: {a['action']}")
    if not advice:
        advice.append("No alert thresholds are forecast to be crossed.")
    return {"headline": headline[:LIMITS["headline"]], "body": " ".join(parts) or "No forecast is available.",
            "advice": " ".join(advice)[:LIMITS["advice"]]}


def run_report_agent(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    now, run_id = now_of(state), state["run_id"]
    kind = "alert_update" if state.get("report_reason") == "alert_update" else "daily"
    facts = build_facts(state, ctx)
    generated_by, model, fallback_reason, call_id, content = "template", None, "", "", None
    if ctx.llm.available:
        res = ctx.llm.complete("report_agent", SYSTEM_PROMPT, build_prompt(facts, kind), run_id, make_validator(facts))
        call_id = res.call_id
        if res.ok:
            content, generated_by, model = parse_report_json(res.text), "llm", ctx.llm.config.model
        else:
            fallback_reason = f"LLM {res.status}: {res.error}"
    else:
        fallback_reason = "LLM not available (disabled or no GROQ_API_KEY)"
    if content is None:
        content = template_report(facts)
        logger.warning("report: using deterministic template (%s)", fallback_reason)
    report = {"report_id": new_id(), "run_id": run_id, "kind": kind, "created_at_utc": iso(now), "generated_by": generated_by,
              "model": model, "headline": content["headline"], "body": content["body"], "advice": content["advice"],
              "facts_json": json.dumps(facts, ensure_ascii=False), "alert_ids_json": json.dumps([a["alert_id"] for a in state.get("alerts", [])]),
              "forecast_generated_at_utc": state["forecast"]["generated_at_utc"], "fallback_reason": fallback_reason,
              "llm_call_id": call_id}
    ctx.ledger.add_report(report)
    return {"report": report, "_status": "ok" if generated_by == "llm" else "degraded",
            "_outputs": {"report_id": report["report_id"], "kind": kind, "generated_by": generated_by}}
