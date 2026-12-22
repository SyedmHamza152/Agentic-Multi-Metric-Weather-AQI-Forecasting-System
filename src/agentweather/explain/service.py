"""Explanations that are true for the model being explained, or an honest "unsupported".

  ridge          exact linear attributions: contribution_j = coefficient_j * standardized value_j. For a linear model
                 this equals the SHAP value (independent features, training mean as the baseline). No `shap` needed.
  random_forest  SHAP TreeExplainer when `shap` is installed. Without it: global impurity importance only
                 (labelled as such), and local explanations are reported unsupported.
  sarimax, lstm  unsupported (no valid attribution method is implemented); the result says so.
  wind_direction unsupported: the model works on sin/cos components, so attributions would not be in degrees.
All outputs are plain dicts (JSON-serialisable) for dashboards and reports.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agentweather.models.base import ForecastModel


def _unsupported(model: ForecastModel, reason: str) -> Dict[str, Any]:
    return {"supported": False, "metric": model.metric, "model_family": model.family, "reason": reason}


class ExplainService:
    def __init__(self, model: ForecastModel, table: pd.DataFrame) -> None:
        self.model, self.table = model, table

    # ---- helpers ----
    def _transformed(self, origins: pd.DatetimeIndex) -> np.ndarray:
        X = self.table.reindex(origins)[self.model.feature_cols]
        return self.model.pipe[:-1].transform(X)

    def _check(self) -> Optional[Dict[str, Any]]:
        m = self.model
        if m.metric == "wind_direction":
            return _unsupported(m, "wind direction is modelled as sin/cos components; explanations would not be in degrees")
        if m.family not in ("ridge", "random_forest"):
            return _unsupported(m, f"no explanation method is implemented for '{m.family}' models")
        return None

    def _shap_values(self, Xt: np.ndarray):
        """-> (values (rows, features, outputs), base values (outputs,)) or (None, None) if shap is missing."""
        try:
            import shap
        except ImportError:
            return None, None
        explainer = shap.TreeExplainer(self.model.pipe[-1])
        sv = explainer.shap_values(Xt)
        values = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
        if values.ndim == 2:                         # single-output model
            values = values[:, :, None]
        return values, np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))

    def _contributions(self, origins: pd.DatetimeIndex):
        """-> (contrib (rows, features, outputs), base (outputs,), method) or (None, None, reason)."""
        Xt = self._transformed(origins)
        if self.model.family == "ridge":
            est = self.model.pipe[-1]
            return Xt[:, :, None] * est.coef_.T[None, :, :], np.atleast_1d(np.asarray(est.intercept_)), "linear_exact"
        values, base = self._shap_values(Xt)
        if values is None:
            return None, None, "shap_not_installed"
        return values, base, "shap_tree"

    # ---- public API ----
    def global_importance(self, origins: pd.DatetimeIndex, horizon: int = 24, top_k: int = 15) -> Dict[str, Any]:
        bad = self._check()
        if bad:
            return bad
        cols = self.model.feature_cols
        contrib, _, method = self._contributions(origins)
        if contrib is None:
            if self.model.family == "random_forest":
                imp = self.model.pipe[-1].feature_importances_
                order = np.argsort(imp)[::-1][:top_k]
                return {"supported": True, "method": "impurity_importance", "metric": self.model.metric,
                        "model_family": "random_forest", "horizon": None,
                        "note": "global only, all horizons combined; install `shap` for per-horizon SHAP",
                        "features": [{"feature": cols[i], "importance": float(imp[i])} for i in order]}
            return _unsupported(self.model, "shap is not installed")
        out = np.abs(contrib[:, :, horizon - 1]).mean(axis=0)
        order = np.argsort(out)[::-1][:top_k]
        return {"supported": True, "method": method, "metric": self.model.metric, "model_family": self.model.family,
                "horizon": horizon, "n_origins": int(len(origins)),
                "features": [{"feature": cols[i], "importance": float(out[i])} for i in order]}

    def explain_forecast(self, origin: pd.Timestamp, horizon: int = 24, top_k: int = 10) -> Dict[str, Any]:
        bad = self._check()
        if bad:
            return bad
        origins = pd.DatetimeIndex([origin])
        contrib, base, method = self._contributions(origins)
        if contrib is None:
            return _unsupported(self.model, "local explanations for random forests need the `shap` package")
        cols = self.model.feature_cols
        raw = self.table.reindex(origins)[cols].iloc[0]
        c = contrib[0, :, horizon - 1]
        order = np.argsort(np.abs(c))[::-1][:top_k]
        feats: List[Dict[str, Any]] = [{"feature": cols[i], "value": None if pd.isna(raw.iloc[i]) else float(raw.iloc[i]),
                                         "contribution": float(c[i])} for i in order]
        res = {"supported": True, "method": method, "metric": self.model.metric, "model_family": self.model.family,
               "origin_utc": pd.Timestamp(origin).isoformat(), "horizon": horizon, "features": feats,
               "note": "contributions are in the model's output units; missing inputs were replaced by the training median"}
        if base is not None:
            res["base_value"] = float(base[horizon - 1])
            res["prediction_in_model_space"] = float(base[horizon - 1] + c.sum())
        return res
