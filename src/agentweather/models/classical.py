"""Classical machine learning: Ridge regression and Random Forest on the engineered lag/rolling features.

Both predict all 24 horizons at once (direct multi-output strategy), so there is no error build-up from
feeding predictions back in. Imputation and scaling are inside a scikit-learn Pipeline, so they are fitted on
the training rows only. Hyper-parameters are tuned with walk-forward folds INSIDE the training period.
Columns that are mostly empty in the training rows are dropped (COLUMN_COVERAGE) rather than guessed.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.models.base import ForecastModel, ModelUnavailable
from agentweather.models.data import feature_columns, target_matrix
from agentweather.models.splits import walk_forward_folds
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

COLUMN_COVERAGE = 0.5          # a feature must have data in >= 50 % of training rows
MIN_ROW_FEATURE_FRACTION = 0.3  # at forecast time a row needs >= 30 % of the used features, else NaN forecast


class _SklearnModel(ForecastModel):
    def _make(self, params: Dict[str, Any]) -> Pipeline:
        raise NotImplementedError

    def _grid(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _select_columns(self, table: pd.DataFrame, origins: pd.DatetimeIndex) -> List[str]:
        cols = feature_columns(table)
        coverage = table.loc[origins, cols].notna().mean()
        keep = [c for c in cols if coverage[c] >= COLUMN_COVERAGE]
        self.params["columns_dropped_low_coverage"] = len(cols) - len(keep)
        if not keep:
            raise ModelUnavailable("no feature has enough data in the training rows")
        return keep

    def fit(self, table: pd.DataFrame, train_origins: pd.DatetimeIndex) -> Dict[str, Any]:
        self.feature_cols = self._select_columns(table, train_origins)
        X = table.loc[train_origins, self.feature_cols]
        Z = self.codec.encode(target_matrix(table, self.metric, train_origins, self.horizon))
        best, scores = self._tune(table, train_origins)
        self.pipe = self._make(best).fit(X, Z)
        self.params.update(best)
        return {"best_params": best, "cv_rmse": scores, "n_train_rows": int(len(X)),
                "n_features": len(self.feature_cols),
                "columns_dropped_low_coverage": self.params["columns_dropped_low_coverage"]}

    def _tune(self, table, train_origins):
        grid = self._grid()
        folds = list(walk_forward_folds(train_origins, self.cfg.cv_splits, self.cfg.gap_hours))
        if len(grid) == 1 or not folds:
            logger.warning("%s/%s: not enough rows for walk-forward tuning; using %s",
                           self.metric, self.family, grid[0])
            return grid[0], {"skipped": "too few rows for walk-forward folds"}
        results = []
        for params in grid:
            errs = []
            for tr, va in folds:
                model = self._make(params).fit(table.loc[tr, self.feature_cols],
                                               self.codec.encode(target_matrix(table, self.metric, tr, self.horizon)))
                pred = model.predict(table.loc[va, self.feature_cols])
                true = self.codec.encode(target_matrix(table, self.metric, va, self.horizon))
                errs.append(float(np.sqrt(np.nanmean((pred - true) ** 2))))
            results.append((float(np.mean(errs)), params))
        results.sort(key=lambda r: r[0])
        return results[0][1], [{"params": p, "cv_rmse": s} for s, p in results]

    def predict(self, table: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        X = table.reindex(origins)[self.feature_cols]
        out = self.codec.decode(self.pipe.predict(X))
        thin = X.notna().mean(axis=1).to_numpy() < MIN_ROW_FEATURE_FRACTION
        out[thin, :] = np.nan                      # too little input: no forecast rather than a made-up one
        return out

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, path / "pipeline.joblib")
        self._write_info(path)

    @classmethod
    def load(cls, path: Path) -> "_SklearnModel":
        info = cls._read_info(path)
        from agentweather.config.settings import TrainingConfig
        m = cls(info["metric"], TrainingConfig(), info["horizon"])
        m.feature_cols, m.params = info["feature_cols"], info["params"]
        m.pipe = joblib.load(Path(path) / "pipeline.joblib")
        return m


class RidgeModel(_SklearnModel):
    family = "ridge"

    def _grid(self):
        return [{"alpha": float(a)} for a in self.cfg.ridge_alphas]

    def _make(self, params):
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                         ("model", Ridge(alpha=params["alpha"]))])


class RandomForestModel(_SklearnModel):
    family = "random_forest"

    def _grid(self):
        return [{"max_depth": d, "min_samples_leaf": l}
                for d, l in itertools.product(self.cfg.rf_max_depth, self.cfg.rf_min_samples_leaf)]

    def _make(self, params):
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("model", RandomForestRegressor(n_estimators=self.cfg.rf_n_estimators,
                                                         max_depth=params["max_depth"],
                                                         min_samples_leaf=params["min_samples_leaf"],
                                                         n_jobs=2, random_state=self.cfg.random_seed))])
