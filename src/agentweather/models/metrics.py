"""Forecast metrics, overall and per horizon. Missing pairs are dropped, never filled.

regression metrics        : rmse, mae, r2
rain_probability          : brier (primary), precision, recall, f1 (at a probability threshold), roc_auc
wind_direction            : circular mae and rmse in degrees (error wraps at 180)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

PRIMARY = {"rain_probability": "brier", "wind_direction": "circ_mae"}


def primary_metric_name(metric: str) -> str:
    return PRIMARY.get(metric, "rmse")


def _pairs(y: np.ndarray, p: np.ndarray):
    y, p = np.asarray(y, dtype=float).ravel(), np.asarray(p, dtype=float).ravel()
    keep = np.isfinite(y) & np.isfinite(p)
    return y[keep], p[keep]


def circular_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest angle between two directions, 0..180 degrees."""
    return np.abs((np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0)


def regression_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, Optional[float]]:
    y, p = _pairs(y, p)
    if len(y) == 0:
        return {"n": 0, "rmse": None, "mae": None, "r2": None}
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = None if ss_tot == 0 else 1.0 - float((err ** 2).sum()) / ss_tot
    return {"n": int(len(y)), "rmse": float(math.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()), "r2": r2}


def circular_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, Optional[float]]:
    y, p = _pairs(y, p)
    if len(y) == 0:
        return {"n": 0, "circ_mae": None, "circ_rmse": None}
    e = circular_error_deg(y, p)
    return {"n": int(len(y)), "circ_mae": float(e.mean()), "circ_rmse": float(math.sqrt((e ** 2).mean()))}


def probability_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> Dict[str, Optional[float]]:
    y, p = _pairs(y, p)
    if len(y) == 0:
        return {"n": 0, "brier": None, "precision": None, "recall": None, "f1": None, "roc_auc": None}
    p = np.clip(p, 0.0, 1.0)
    pred = p >= threshold
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if (tp + fp + fn) else None)
    auc = None
    if len(np.unique(y)) == 2:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, p))
    return {"n": int(len(y)), "brier": float(((p - y) ** 2).mean()), "precision": precision, "recall": recall,
            "f1": f1, "roc_auc": auc, "positives": int((y == 1).sum())}


def evaluate(metric: str, y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> Dict:
    """y_true / y_pred are (rows, horizons) in raw units (degrees, 0-1 probabilities, ...)."""
    fn = {"wind_direction": circular_metrics}.get(metric)
    if metric == "rain_probability":
        fn = lambda a, b: probability_metrics(a, b, threshold)      # noqa: E731
    fn = fn or regression_metrics
    horizons = y_true.shape[1]
    per_h: List[Dict] = [{"horizon": h + 1, **fn(y_true[:, h], y_pred[:, h])} for h in range(horizons)]
    return {"overall": fn(y_true, y_pred), "per_horizon": per_h}
