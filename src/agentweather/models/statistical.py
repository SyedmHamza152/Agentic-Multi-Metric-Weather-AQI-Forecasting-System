"""Statistical model: SARIMAX with a 24-hour season on the metric's own hourly history.

Univariate by design (no exogenous inputs): it captures the daily cycle and short-term persistence.
Not used for rain probability (a 0/1 event) or wind direction (circular): those are reported as not applicable.
Parameters are estimated on the training period only. For each forecast origin the Kalman filter runs on data
up to that origin and forecasts 24 steps dynamically, so nothing after the origin is used.
Needs the `statsmodels` package.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from agentweather.models.base import ForecastModel, ModelUnavailable
from agentweather.models.data import observed_series
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)
NOT_APPLICABLE = ("rain_probability", "wind_direction")


def _sarimax():
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError as exc:
        raise ModelUnavailable("statsmodels is not installed (pip install statsmodels)") from exc
    return SARIMAX


class SarimaxModel(ForecastModel):
    family = "sarimax"

    def __init__(self, metric, cfg, horizon=24):
        super().__init__(metric, cfg, horizon)
        if metric in NOT_APPLICABLE:
            raise ModelUnavailable(f"SARIMAX is not applicable to {metric}")

    def _model(self, endog: pd.Series):
        SARIMAX = _sarimax()
        return SARIMAX(endog, order=tuple(self.cfg.sarimax_order),
                       seasonal_order=tuple(self.cfg.sarimax_seasonal_order), trend="c",
                       enforce_stationarity=False, enforce_invertibility=False)

    def fit(self, table: pd.DataFrame, train_origins: pd.DatetimeIndex) -> Dict[str, Any]:
        obs = observed_series(table, self.metric)
        endog = obs[obs.index <= train_origins.max()]
        endog = endog.loc[endog.first_valid_index():]
        if endog.notna().sum() < 3 * self.cfg.sarimax_seasonal_order[-1]:
            raise ModelUnavailable("fewer than three seasonal cycles of observations")
        res = self._model(endog).fit(disp=False, maxiter=100)
        self.params = {"order": list(self.cfg.sarimax_order),
                       "seasonal_order": list(self.cfg.sarimax_seasonal_order),
                       "coefficients": {k: float(v) for k, v in res.params.items()}}
        return {"best_params": self.params, "n_train_obs": int(endog.notna().sum()), "aic": float(res.aic)}

    def predict(self, table: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        obs = observed_series(table, self.metric)
        last = origins.max()
        obs = obs[obs.index <= last]
        obs = obs.loc[obs.first_valid_index():]
        mod = self._model(obs)
        coef = self.params["coefficients"]
        res = mod.smooth(np.array([coef[n] for n in mod.param_names], dtype=float))
        out = np.full((len(origins), self.horizon), np.nan)
        for i, t in enumerate(origins):
            if t not in obs.index or np.isnan(obs.get(t, np.nan)):
                continue                                   # no observation at the origin: no forecast
            pos = obs.index.get_loc(t)
            pred = res.get_prediction(start=pos + 1, end=pos + self.horizon, dynamic=0).predicted_mean
            out[i, :] = np.asarray(pred, dtype=float)
        return out

    def save(self, path: Path) -> None:
        self._write_info(path)

    @classmethod
    def load(cls, path: Path) -> "SarimaxModel":
        from agentweather.config.settings import TrainingConfig
        info = cls._read_info(path)
        cfg = TrainingConfig(sarimax_order=tuple(info["params"]["order"]),
                             sarimax_seasonal_order=tuple(info["params"]["seasonal_order"]))
        m = cls(info["metric"], cfg, info["horizon"])
        m.params = info["params"]
        return m
