"""The naive benchmark every model must beat: predict the value from the same hour on the previous day.

For a forecast made at time t about t+h (h = 1..24) this is obs(t+h-24), which is always at or before t,
so it is available at forecast time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.models.data import observed_series


def baseline_predict(table: pd.DataFrame, metric: str, origins: pd.DatetimeIndex, horizon: int = 24) -> np.ndarray:
    obs = observed_series(table, metric)
    cols = [obs.shift(24 - h).reindex(origins).to_numpy(dtype=float) for h in range(1, horizon + 1)]
    return np.column_stack(cols)
