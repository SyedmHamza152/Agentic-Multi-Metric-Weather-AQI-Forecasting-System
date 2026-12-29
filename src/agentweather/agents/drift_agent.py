"""Drift Agent: watches for data drift (live features no longer look like the training data) and model drift
(recent forecast errors much worse than at validation).

Data drift   Population Stability Index (PSI) per feature, live window vs the model's training window, plus a
             Kolmogorov-Smirnov statistic for reference. Hourly data is autocorrelated, so KS p-values are shown but
             only PSI decides. Calendar features (hour, month, ...) are excluded because they differ by construction.
             PSI < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant.
Model drift  Stored forecasts from the ledger are matched with what was actually observed. Recent MAE/RMSE (or Brier,
             circular MAE) are compared with the model's registered validation score; a trend compares the first and
             second half of the window. Too few matched pairs means "insufficient history", never a verdict.
Every drift condition is stored as ONE event in the ledger (repeat sightings update it). Retraining requests are
created by the separate retraining step, once per unresolved problem.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from agentweather.agents.context import AgentContext
from agentweather.agents.ledger import iso
from agentweather.agents.state import AgentState, now_of
from agentweather.config.settings import DriftConfig
from agentweather.features.builder import TIME_COLS
from agentweather.models.data import observed_series
from agentweather.models.metrics import circular_error_deg, primary_metric_name, regression_metrics
from agentweather.models.training import registry_model_name
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)
EPS = 1e-4


def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> Optional[float]:
    """Population Stability Index with bins from reference quantiles. None if the feature is (nearly) constant."""
    ref, liv = np.asarray(reference, dtype=float), np.asarray(live, dtype=float)
    ref, liv = ref[np.isfinite(ref)], liv[np.isfinite(liv)]
    if len(ref) == 0 or len(liv) == 0:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    p_ref = np.histogram(ref, edges)[0] / len(ref)
    p_liv = np.histogram(liv, edges)[0] / len(liv)
    p_ref, p_liv = np.clip(p_ref, EPS, None), np.clip(p_liv, EPS, None)
    return float(np.sum((p_liv - p_ref) * np.log(p_liv / p_ref)))


def detect_data_drift(table: pd.DataFrame, feature_cols: List[str], ref_start: pd.Timestamp, ref_end: pd.Timestamp,
                      now: pd.Timestamp, cfg: DriftConfig) -> Dict[str, Any]:
    cols = [c for c in feature_cols if c in table.columns and c not in TIME_COLS]
    ref = table.loc[(table.index >= ref_start) & (table.index <= ref_end), cols]
    end = min(now.floor("h"), table.index[-1])
    live = table.loc[(table.index > end - pd.Timedelta(hours=cfg.live_window_hours)) & (table.index <= end), cols]
    if len(ref.dropna(how="all")) < cfg.min_reference_rows or len(live.dropna(how="all")) < cfg.min_live_rows:
        return {"status": "insufficient_data", "reference_rows": int(len(ref.dropna(how="all"))),
                "live_rows": int(len(live.dropna(how="all"))), "drifted": False}
    scores = []
    for c in cols:
        r, l = ref[c].dropna().to_numpy(), live[c].dropna().to_numpy()
        if len(r) < 30 or len(l) < 12:
            continue
        p = psi(r, l, cfg.bins)
        if p is None:
            continue
        ks = stats.ks_2samp(r, l)
        scores.append({"feature": c, "psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue)})
    if len(scores) < 5:
        return {"status": "insufficient_data", "reason": "fewer than 5 comparable features", "drifted": False}
    drifted = [s for s in scores if s["psi"] >= cfg.psi_threshold]
    fraction = len(drifted) / len(scores)
    return {"status": "evaluated", "features_evaluated": len(scores), "features_drifted": len(drifted),
            "fraction_drifted": round(fraction, 3), "max_psi": max(s["psi"] for s in scores),
            "top_features": sorted(scores, key=lambda s: -s["psi"])[:10],
            "drifted": fraction >= cfg.feature_breach_fraction,
            "thresholds": {"psi_per_feature": cfg.psi_threshold, "fraction_of_features": cfg.feature_breach_fraction},
            "reference_window": [iso(ref_start), iso(ref_end)], "live_window_end": iso(end)}


def _errors(metric: str, truth: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    if metric == "wind_direction":
        e = circular_error_deg(truth, pred)
        return {"primary": float(e.mean()), "mae": float(e.mean()), "abs_errors": e}
    if metric == "rain_probability":
        e = (pred - truth) ** 2
        return {"primary": float(e.mean()), "mae": float(np.abs(pred - truth).mean()), "abs_errors": np.abs(pred - truth)}
    m = regression_metrics(truth, pred)
    return {"primary": m["rmse"], "mae": m["mae"], "abs_errors": np.abs(pred - truth)}


def detect_model_drift(table: pd.DataFrame, metric: str, forecasts: pd.DataFrame, validation_metrics: Dict[str, float],
                       cfg: DriftConfig) -> Dict[str, Any]:
    prim = primary_metric_name(metric)
    ref_score = validation_metrics.get(prim)
    obs = observed_series(table, metric).dropna()
    if forecasts is None or forecasts.empty or obs.empty or ref_score is None:
        return {"status": "insufficient_history", "primary_metric": prim, "n_pairs": 0, "drifted": False}
    end = obs.index.max()
    window = forecasts[(forecasts["forecast_timestamp_utc"] > end - pd.Timedelta(hours=cfg.error_window_hours))
                       & (forecasts["forecast_timestamp_utc"] <= end)].copy()
    window["obs"] = obs.reindex(window["forecast_timestamp_utc"]).to_numpy()
    window = window.dropna(subset=["obs"]).sort_values("forecast_timestamp_utc")
    if len(window) < cfg.min_error_pairs:
        return {"status": "insufficient_history", "primary_metric": prim, "n_pairs": int(len(window)),
                "needed_pairs": cfg.min_error_pairs, "drifted": False}
    pred = window["value"].to_numpy(dtype=float) / (100.0 if metric == "rain_probability" else 1.0)
    truth = window["obs"].to_numpy(dtype=float)
    err = _errors(metric, truth, pred)
    ts = window["forecast_timestamp_utc"]
    half = len(window) // 2
    first, second = err["abs_errors"][:half].mean(), err["abs_errors"][half:].mean()
    hours = (ts - ts.iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    slope_day = float(np.polyfit(hours, err["abs_errors"], 1)[0] * 24) if hours.max() > 0 else 0.0
    ratio = err["primary"] / ref_score if ref_score > 0 else float("inf")
    violations = []
    if ratio > cfg.error_ratio_threshold:
        violations.append(f"recent {prim} is {ratio:.2f}x the validation {prim} (limit {cfg.error_ratio_threshold}x)")
    worsening = second > first * cfg.trend_increase_ratio
    return {"status": "evaluated", "primary_metric": prim, "n_pairs": int(len(window)),
            "recent_primary": round(err["primary"], 4), "recent_mae": round(err["mae"], 4),
            "recent_rmse": round(float(np.sqrt((err["abs_errors"] ** 2).mean())), 4) if metric not in ("rain_probability", "wind_direction") else None,
            "validation_primary": round(float(ref_score), 4), "ratio_to_validation": round(float(ratio), 3),
            "first_half_mae": round(float(first), 4), "second_half_mae": round(float(second), 4),
            "error_trend": "worsening" if worsening else "stable_or_improving", "error_slope_per_day": round(slope_day, 4),
            "violations": violations, "drifted": bool(violations),
            "thresholds": {"error_ratio": cfg.error_ratio_threshold, "trend_ratio": cfg.trend_increase_ratio,
                           "min_pairs": cfg.min_error_pairs}}


def _metadata(ctx: AgentContext, entry):
    meta = entry.metadata
    if (not meta.feature_columns or not meta.data_window_utc) and hasattr(ctx.registry, "load_metadata"):
        meta = ctx.registry.load_metadata(entry.name, entry.version)
    return meta


def run_drift_agent(state: AgentState, ctx: AgentContext) -> Dict[str, Any]:
    now, cfg, run_id = now_of(state), ctx.settings.agents.drift, state["run_id"]
    table = ctx.table()
    result: Dict[str, Any] = {"data": {}, "model": {}}
    events: List[Dict[str, Any]] = []
    for metric in ctx.settings.forecast.metrics:
        entry = ctx.registry.get_latest(registry_model_name(metric))
        if entry is None:
            continue
        meta = _metadata(ctx, entry)
        window = meta.data_window_utc or {}
        if meta.feature_columns and window.get("train_start") and window.get("train_end"):
            data = detect_data_drift(table, meta.feature_columns, pd.Timestamp(window["train_start"]),
                                     pd.Timestamp(window["train_end"]), now, cfg)
        else:
            data = {"status": "insufficient_data", "reason": "registered model has no training window metadata", "drifted": False}
        end = now.floor("h")
        fc = ctx.ledger.forecasts_between(metric, end - pd.Timedelta(hours=cfg.error_window_hours + 24), end)
        model = detect_model_drift(table, metric, fc, entry.metadata.validation_metrics, cfg)
        result["data"][metric], result["model"][metric] = data, model
        for kind, res in (("data", data), ("model", model)):
            if res.get("drifted"):
                ev = ctx.ledger.record_drift(run_id, kind, metric, res, res.get("thresholds", {}), now)
                events.append({"event_id": ev["event_id"], "kind": kind, "metric": metric, "is_new": ev["is_new"],
                               "seen_count": ev.get("seen_count", 1), "model_version": entry.version})
            elif res.get("status") == "evaluated":
                open_ev = ctx.ledger.open_drift_event(kind, metric)
                if open_ev:
                    ctx.ledger.resolve_drift(open_ev["event_id"], "condition cleared: no longer above thresholds", now)
                    logger.info("drift event %s (%s/%s) cleared", open_ev["event_id"][:8], kind, metric)
    logger.info("drift: %d active event(s)", len(events))
    return {"drift": result, "drift_events": events, "_outputs": {"events": len(events), "metrics": list(result["data"])}}
