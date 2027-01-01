"""Forecast Agent: newest features + best registered model per metric -> 24 hourly predictions, validated and stored.

Also `prepare_data`, the first step of a run: optionally rebuild the processed features from raw data, then make
sure usable data exists. Metrics without a registered model are reported as unavailable (never invented).
"""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from agentweather.agents.context import AgentContext
from agentweather.agents.ledger import iso
from agentweather.agents.state import AgentState, now_of
from agentweather.forecasting.service import ForecastResult, ForecastService
from agentweather.models.codecs import METRIC_RANGES
from agentweather.models.data import observed_series
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)


def forecast_to_dict(result: ForecastResult) -> Dict[str, Any]:
    return {
        "generated_at_utc": iso(result.generated_at_utc), "feature_timestamp_utc": iso(result.feature_timestamp_utc),
        "city": result.city, "notes": list(result.notes), "provenance": result.provenance,
        "metrics": {m: {"status": f.status, "reason": f.reason, "unit": f.unit, "model_name": f.model_name,
                        "model_version": f.model_version, "model_family": f.model_family,
                        "clipped_values": f.clipped_values,
                        "values": [{**v, "forecast_timestamp_utc": iso(v["forecast_timestamp_utc"])} for v in f.values]}
                    for m, f in result.metrics.items()},
    }


def latest_observations(table: pd.DataFrame, metrics, now: pd.Timestamp, max_age_hours: int = 6) -> Dict[str, Any]:
    """Most recent OBSERVED value per metric (rebuilt from the data, never from a forecast)."""
    out: Dict[str, Any] = {}
    for m in metrics:
        col = f"target_{m}_h1"
        if col not in table.columns:
            continue
        s = observed_series(table, m).dropna()
        s = s[s.index <= now.floor("h")]
        if s.empty or (now.floor("h") - s.index[-1]) > pd.Timedelta(hours=max_age_hours):
            continue
        v = float(s.iloc[-1] * 100.0) if m == "rain_probability" else float(s.iloc[-1])
        out[m] = {"value": v, "observed_at_utc": iso(s.index[-1])}
    return out


def prepare_data(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    """Run once before the agents: refresh processed features (if enabled) and check that a table exists."""
    update: Dict[str, Any] = {"data_ready": False}
    if ctx.settings.agents.refresh_features and ctx.refresh_features is not None:
        ctx.refresh_features()
    table = ctx.table(reload=True)
    if table is None or table.empty:
        raise RuntimeError("no processed feature table available; run ingestion and the feature pipeline")
    update.update(data_ready=True, feature_ref={"last_row_utc": iso(table.index[-1]), "rows": int(len(table))})
    return update


def run_forecast_agent(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    now = now_of(state)
    table = ctx.table()
    service = ForecastService(ctx.settings, ctx.registry, forecast_store=ctx.forecast_store)
    result = service.forecast(table=table, now=now.to_pydatetime(), save=ctx.forecast_store is not None)
    forecast = forecast_to_dict(result)
    stored = ctx.ledger.add_forecast_run(state["run_id"], forecast, ctx.settings.city.name, now)
    ok = [m for m, f in forecast["metrics"].items() if f["status"] == "ok"]
    status = "ok" if len(ok) == len(forecast["metrics"]) else ("degraded" if ok else "no_forecast")
    logger.info("forecast: %d/%d metrics available, %d ledger rows", len(ok), len(forecast["metrics"]), stored)
    return {"forecast": forecast, "forecast_run_ok": bool(ok),
            "observations": latest_observations(table, ctx.settings.forecast.metrics, now),
            "feature_ref": {**state.get("feature_ref", {}), "feature_timestamp_utc": forecast["feature_timestamp_utc"]},
            "_status": status, "_outputs": {"metrics_ok": ok, "ledger_rows": stored}}
