"""Train, compare, select and register models for one metric (or all of them).

Order of operations per metric
  1. keep only origins with all 24 future values known; split chronologically (train | gap | val | gap | test)
  2. refuse honestly (`insufficient_data`) if there are too few rows or, for rain, no rain events
  3. score the 24h-ago baseline; fit every model family on TRAIN only; score on validation and test
  4. select by validation; must beat the baseline; must beat the registered model to replace it
  5. register the winner (artifact + metadata) in the model registry
Nothing is fabricated: families that cannot run are listed with the reason.
"""
from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from agentweather.config.settings import Settings
from agentweather.models.base import ModelUnavailable
from agentweather.models.baseline import baseline_predict
from agentweather.models.data import complete_origins, feature_columns, target_matrix
from agentweather.models.io import create_model, load_model
from agentweather.models.metrics import evaluate, primary_metric_name
from agentweather.models.selection import primary_score, select_best, should_replace
from agentweather.models.splits import chronological_split
from agentweather.registry.local_registry import ModelRegistry
from agentweather.registry.metadata import ModelMetadata
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)


def registry_model_name(metric: str) -> str:
    return f"agentweather_{metric}"


def _flat_metrics(evaluation: Dict[str, Any], metric: str, baseline_score: Optional[float]) -> Dict[str, float]:
    out = {k: float(v) for k, v in evaluation["overall"].items() if isinstance(v, (int, float)) and v is not None and k != "n"}
    if baseline_score is not None:
        out[f"baseline_{primary_metric_name(metric)}"] = float(baseline_score)
    return out


def train_metric(
    table: pd.DataFrame,
    metric: str,
    settings: Settings,
    registry: Optional[ModelRegistry] = None,
    families: Optional[Iterable[str]] = None,
    register: bool = True,
) -> Dict[str, Any]:
    cfg, horizon = settings.training, settings.forecast.horizon_hours
    families = list(families or cfg.families)
    result: Dict[str, Any] = {"metric": metric, "status": "pending", "reason": "", "candidates": {},
                              "primary_metric": primary_metric_name(metric)}

    origins = complete_origins(table, metric, horizon)
    split = chronological_split(origins, cfg.train_frac, cfg.val_frac, cfg.gap_hours)
    result["rows"] = {"complete_origins": int(len(origins)), **split.sizes()}
    if len(origins):
        result["data_window_utc"] = {"start": origins.min().isoformat(), "end": origins.max().isoformat()}

    problem = None
    if len(split.train) < cfg.min_train_rows:
        problem = f"only {len(split.train)} training rows (need {cfg.min_train_rows})"
    elif len(split.val) < cfg.min_val_rows:
        problem = f"only {len(split.val)} validation rows (need {cfg.min_val_rows})"
    elif len(split.test) < cfg.min_test_rows:
        problem = f"only {len(split.test)} test rows (need {cfg.min_test_rows})"
    elif metric == "rain_probability":
        y_tr = target_matrix(table, metric, split.train, horizon)
        if len(np.unique(y_tr[~np.isnan(y_tr)])) < 2:
            problem = "no rain events (or no dry hours) in the training period"
    if problem:
        result.update(status="insufficient_data", reason=problem)
        logger.warning("%s: insufficient data: %s", metric, problem)
        return result

    # ---- baseline and evaluation windows (rows where the baseline exists, so everyone is scored alike) ----
    def window(idx: pd.DatetimeIndex):
        base = baseline_predict(table, metric, idx, horizon)
        keep = ~np.isnan(base).any(axis=1)
        return idx[keep], base[keep]

    val_idx, base_val = window(split.val)
    test_idx, base_test = window(split.test)
    y_val, y_test = (target_matrix(table, metric, val_idx, horizon), target_matrix(table, metric, test_idx, horizon))
    thr = cfg.rain_threshold
    result["baseline"] = {"name": "same hour 24 h earlier", "val": evaluate(metric, y_val, base_val, thr),
                          "test": evaluate(metric, y_test, base_test, thr)}
    result["rows"].update(val_scored=int(len(val_idx)), test_scored=int(len(test_idx)))

    fitted = {}
    for family in families:
        entry: Dict[str, Any] = {"status": "ok"}
        started = time.time()
        try:
            model = create_model(family, metric, cfg, horizon)
            info = model.fit(table, split.train)
            entry["fit"] = {k: v for k, v in info.items() if k != "es_loss_history"}
            entry["val"] = evaluate(metric, y_val, model.predict(table, val_idx), thr)
            entry["test"] = evaluate(metric, y_test, model.predict(table, test_idx), thr)
            entry["seconds"] = round(time.time() - started, 1)
            fitted[family] = model
        except ModelUnavailable as exc:
            entry = {"status": "unavailable", "reason": str(exc)}
            logger.warning("%s/%s unavailable: %s", metric, family, exc)
        except Exception as exc:                                  # a failing family must not stop the others
            entry = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
            logger.exception("%s/%s failed", metric, family)
        result["candidates"][family] = entry

    winner, why = select_best(result["candidates"], result["baseline"]["val"], metric, cfg.baseline_margin)
    result["selection"] = {"winner": winner, "reason": why}
    if winner is None:
        result.update(status="no_model_selected", reason=why)
        return result

    result["status"] = "selected"
    result["reason"] = why
    result["registered"] = None
    if register and registry is not None:
        result["registered"] = _maybe_register(table, metric, settings, registry, winner, fitted[winner], result,
                                               val_idx, y_val, split)
        if result["registered"].get("version") is None:
            result["status"] = "selected_not_registered"
    return result


def _maybe_register(table, metric, settings, registry, family, model, result, val_idx, y_val, split) -> Dict[str, Any]:
    cfg, name = settings.training, registry_model_name(metric)
    challenger = primary_score(result["candidates"][family]["val"], metric)

    champion_score, champion_info = None, None
    current = registry.get_latest(name)
    if current is not None:
        try:
            champ = load_model(registry.download(name, current.version))
            champion_score = primary_score(evaluate(metric, y_val, champ.predict(table, val_idx),
                                                    cfg.rain_threshold), metric)
            champion_info = {"version": current.version, "val_score_on_new_window": champion_score}
        except Exception as exc:
            logger.warning("%s: could not evaluate registered v%s (%s); treating as unusable", name, current.version, exc)
            champion_info = {"version": current.version, "error": f"{type(exc).__name__}: {exc}"}
    replace, why = should_replace(challenger, champion_score, cfg.replace_margin)
    out: Dict[str, Any] = {"model_name": name, "champion": champion_info, "decision": why}
    if not replace:
        out["version"] = None
        return out

    flat = _flat_metrics(result["candidates"][family]["val"], metric, primary_score(result["baseline"]["val"], metric))
    flat = {k: v for k, v in flat.items() if np.isfinite(v)}
    meta = ModelMetadata(
        model_name=name, target_metric=metric, model_family=family, horizons=list(range(1, settings.forecast.horizon_hours + 1)),
        feature_columns=list(model.feature_cols), feature_schema={c: str(table[c].dtype) for c in model.feature_cols if c in table.columns},
        validation_metrics=flat,
        training_config={"params": result["candidates"][family]["fit"].get("best_params"), "split_rows": result["rows"],
                         "gap_hours": cfg.gap_hours, "baseline": result["baseline"]["name"],
                         "selection": result["selection"]["reason"]},
        data_window_utc={"train_start": split.train.min().isoformat(), "train_end": split.train.max().isoformat(),
                         "val_start": split.val.min().isoformat(), "val_end": split.val.max().isoformat()},
        notes="Selected on validation only; test metrics are in the training report.")
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "artifact"
        model.save(art)
        registered = registry.register(name, art, meta)
    out["version"] = registered.version
    logger.info("%s: registered %s v%d (%s)", metric, name, registered.version, family)
    return out


def train_all(table: pd.DataFrame, settings: Settings, registry: Optional[ModelRegistry] = None,
              metrics: Optional[Iterable[str]] = None, families: Optional[Iterable[str]] = None,
              register: bool = True) -> Dict[str, Any]:
    results = {m: train_metric(table, m, settings, registry, families, register)
               for m in (metrics or settings.forecast.metrics)}
    return {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "results": results}
