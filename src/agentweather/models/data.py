"""Turns the Phase 2 processed tables into model-ready data.

One merged table (indexed by UTC hour on a regular hourly grid) holds features and the 24 targets per metric.
Models are handed the whole table plus a list of ORIGIN times; they only read data at or before each origin
for inputs, and the target columns of TRAINING origins for fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from agentweather.store.base import DataStore
from agentweather.utils.exceptions import DataValidationError

GROUPS = ("cleaned_weather_features", "cleaned_air_quality_features", "forecast_training_targets")
SEQUENCE_EXCLUDE = ("_lag_", "_roll_", "_roc_")      # the LSTM sees raw hourly steps instead of engineered lags
NOT_FEATURES = ("n_outlier_flags",)


def _utc_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
    return out.drop_duplicates("timestamp_utc", keep="last").set_index("timestamp_utc").sort_index()


def load_training_table(store: DataStore) -> pd.DataFrame:
    """Merge the three processed groups on timestamp_utc into one regular hourly table."""
    frames = []
    for name in GROUPS:
        df = store.load(name)
        if df is None or df.empty:
            raise DataValidationError(f"processed dataset '{name}' is empty; run the feature pipeline first")
        frames.append(_utc_index(df))
    weather, air, targets = frames
    drop = [c for c in ("city", "timestamp_pkt") if c in air.columns]
    table = weather.join(air.drop(columns=drop), how="outer", rsuffix="_air")
    table = table.join(targets.drop(columns=[c for c in drop if c in targets.columns]), how="outer", rsuffix="_tgt")
    table = table.asfreq("h")                        # explicit gaps: a missing hour is a NaN row, not a skipped row
    return table


def feature_columns(table: pd.DataFrame, sequence: bool = False) -> List[str]:
    cols = []
    for c in table.columns:
        if c.startswith("target_") or any(x in c for x in NOT_FEATURES):
            continue
        if not pd.api.types.is_numeric_dtype(table[c]) or pd.api.types.is_bool_dtype(table[c]):
            continue
        if sequence and any(x in c for x in SEQUENCE_EXCLUDE):
            continue
        cols.append(c)
    return cols


def target_columns(metric: str, horizon: int = 24) -> List[str]:
    return [f"target_{metric}_h{k}" for k in range(1, horizon + 1)]


def target_matrix(table: pd.DataFrame, metric: str, origins: pd.DatetimeIndex, horizon: int = 24) -> np.ndarray:
    cols = target_columns(metric, horizon)
    missing = [c for c in cols if c not in table.columns]
    if missing:
        raise DataValidationError(f"target columns missing for '{metric}': {missing[:3]}...")
    return table.loc[origins, cols].to_numpy(dtype=float)


def observed_series(table: pd.DataFrame, metric: str) -> pd.Series:
    """The metric's own observations by hour, rebuilt from the targets: obs(t) = target_h1 at row t-1."""
    return table[f"target_{metric}_h1"].shift(1).rename(f"obs_{metric}")


def complete_origins(table: pd.DataFrame, metric: str, horizon: int = 24) -> pd.DatetimeIndex:
    """Rows whose 24 future values are all known (the only rows usable for training or scoring)."""
    cols = target_columns(metric, horizon)
    if any(c not in table.columns for c in cols):
        return table.index[:0]
    return table.index[table[cols].notna().all(axis=1).to_numpy()]
