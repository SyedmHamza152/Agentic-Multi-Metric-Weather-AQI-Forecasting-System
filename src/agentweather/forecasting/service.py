"""24-hour forecasting service: latest features + best registered model per metric -> 24 hourly predictions.

Rules
  - uses the newest feature row; refuses to forecast from features older than `max_feature_age_hours`
  - one registered model per metric (the registry only holds models that won selection); no model -> that metric
    is reported `unavailable` with the reason; nothing is invented or filled in
  - every forecast row carries its UTC and Asia/Karachi timestamps, model name/version/family and issue time
  - values are checked against physical ranges: out-of-range values are clipped and COUNTED in the result
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agentweather.config.settings import Settings
from agentweather.models.codecs import METRIC_RANGES, METRIC_UNITS
from agentweather.models.data import load_training_table
from agentweather.models.io import load_model
from agentweather.models.training import registry_model_name
from agentweather.registry.local_registry import ModelRegistry
from agentweather.store.base import DataStore
from agentweather.store.hopsworks_schema import FORECASTS
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

# Where a forecast came from. "operational" = produced at run time for the live horizon;
# "backtest" = generated retrospectively against historical feature rows (never mixed
# with operational metrics); "historical_observation"/"reanalysis" describe data, not
# model output, and are reserved for provenance tagging of stored observations.
PROVENANCE_LABELS = ("operational", "backtest", "historical_observation", "reanalysis")


@dataclass
class MetricForecast:
    metric: str
    status: str                      # "ok" | "unavailable"
    reason: str = ""
    unit: str = ""
    model_name: str = ""
    model_version: Optional[int] = None
    model_family: str = ""
    values: List[Dict[str, Any]] = field(default_factory=list)
    clipped_values: int = 0


@dataclass
class ForecastResult:
    city: str
    generated_at_utc: pd.Timestamp
    feature_timestamp_utc: Optional[pd.Timestamp]
    metrics: Dict[str, MetricForecast]
    notes: List[str] = field(default_factory=list)
    provenance: str = "operational"

    @property
    def available(self) -> List[str]:
        return [m for m, f in self.metrics.items() if f.status == "ok"]

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for f in self.metrics.values():
            for v in f.values:
                rows.append({"city": self.city, "metric": f.metric, **v, "unit": f.unit,
                             "model_name": f.model_name, "model_version": f.model_version,
                             "model_family": f.model_family, "generated_at_utc": self.generated_at_utc,
                             "feature_timestamp_utc": self.feature_timestamp_utc})
        return pd.DataFrame(rows)


class ForecastService:
    def __init__(self, settings: Settings, registry: ModelRegistry, feature_store: Optional[DataStore] = None,
                 forecast_store: Optional[DataStore] = None) -> None:
        self.settings, self.registry = settings, registry
        self.feature_store, self.forecast_store = feature_store, forecast_store

    def forecast(self, table: Optional[pd.DataFrame] = None, now: Optional[datetime] = None,
                 save: bool = True, provenance: str = "operational") -> ForecastResult:
        if provenance not in PROVENANCE_LABELS:
            raise ValueError(f"provenance must be one of {PROVENANCE_LABELS}, got {provenance!r}")
        s = self.settings
        now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
        now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
        if table is None:
            if self.feature_store is None:
                raise ValueError("pass a feature table or a feature_store")
            table = load_training_table(self.feature_store)
        usable = table.index[table.index <= now_ts.floor("h")]
        result = ForecastResult(s.city.name, now_ts, None, {}, provenance=provenance)
        if len(usable) == 0:
            result.notes.append("no feature rows at or before the current time")
            return self._all_unavailable(result, "no feature rows available")
        origin = usable.max()
        result.feature_timestamp_utc = origin
        age_h = (now_ts.floor("h") - origin) / pd.Timedelta(hours=1)
        if age_h > s.training.max_feature_age_hours:
            result.notes.append(f"latest features are {age_h:.0f} h old (limit {s.training.max_feature_age_hours} h)")
            return self._all_unavailable(result, f"features are {age_h:.0f} h old; run ingestion and the feature pipeline")

        for metric in s.forecast.metrics:
            result.metrics[metric] = self._forecast_metric(table, metric, origin)
        if save and self.forecast_store is not None:
            frame = result.to_frame()
            if frame.empty:
                logger.warning("no forecasts to store (no metric had a usable model)")
            else:
                added = self.forecast_store.save(FORECASTS.name, frame, FORECASTS.primary_key)
                logger.info("stored %d forecast rows", added)
        return result

    def _all_unavailable(self, result: ForecastResult, reason: str) -> ForecastResult:
        for metric in self.settings.forecast.metrics:
            result.metrics[metric] = MetricForecast(metric, "unavailable", reason, METRIC_UNITS.get(metric, ""))
        return result

    def _forecast_metric(self, table: pd.DataFrame, metric: str, origin: pd.Timestamp) -> MetricForecast:
        name, unit = registry_model_name(metric), METRIC_UNITS[metric]
        entry = self.registry.get_latest(name)
        if entry is None:
            return MetricForecast(metric, "unavailable", "no registered model for this metric", unit)
        try:
            model = load_model(self.registry.download(name, entry.version))
            family = model.family                        # from the artifact itself (works for every registry)
            raw = model.predict(table, pd.DatetimeIndex([origin]))[0]
        except Exception as exc:
            logger.error("%s: model v%s could not produce a forecast: %s", metric, entry.version, exc)
            return MetricForecast(metric, "unavailable", f"model error: {type(exc).__name__}: {exc}", unit, name,
                                  entry.version, entry.metadata.model_family)
        if np.isnan(raw).any():
            return MetricForecast(metric, "unavailable", "model inputs were missing at the forecast origin", unit,
                                  name, entry.version, family)
        values = raw * 100.0 if metric == "rain_probability" else raw      # probability -> percent
        lo, hi = METRIC_RANGES[metric]
        clipped = int(((values < lo) | (values > hi)).sum())
        values = np.clip(values, lo, hi)
        if clipped:
            logger.warning("%s: %d forecast value(s) outside [%s, %s] were clipped", metric, clipped, lo, hi)
        rows = []
        for h, v in enumerate(values, start=1):
            ts = origin + pd.Timedelta(hours=h)
            rows.append({"forecast_timestamp_utc": ts, "forecast_timestamp_pkt": ts.tz_convert(self.settings.forecast.display_timezone).isoformat(),
                         "horizon_hours": h, "value": float(v)})
        return MetricForecast(metric, "ok", "", unit, name, entry.version, family, rows, clipped)
