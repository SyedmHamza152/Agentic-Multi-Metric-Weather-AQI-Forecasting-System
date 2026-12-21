"""Step 4: FLAG statistical outliers; never delete them.

Extreme AQI spikes, heavy rain and heatwaves are real events the forecaster must learn from.
We use a *trailing* robust z-score (median / MAD over the previous 72 h), so a flag at time t only uses
data from t and earlier. Flags are reported for review; they are not used as model features.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_COLUMNS = ("temperature_c", "humidity_pct", "wind_speed_ms", "pressure_hpa", "pm25", "pm10")


def flag_outliers(
    df: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_COLUMNS,
    window: int = 72,
    threshold: float = 8.0,
    min_periods: int = 24,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    out = df.copy()
    counts: Dict[str, int] = {}
    total = pd.Series(0, index=out.index, dtype=int)
    for col in columns:
        if col not in out.columns:
            continue
        past = out[col].shift(1)  # exclude the point being judged from its own baseline
        med = past.rolling(window, min_periods=min_periods).median()
        mad = (past - med).abs().rolling(window, min_periods=min_periods).median()
        scale = (1.4826 * mad).where(lambda s: s > 0)
        z = (out[col] - med).abs() / scale
        flag = (z > threshold).fillna(False)
        if flag.any():
            counts[col] = int(flag.sum())
            total += flag.astype(int)
    out["n_outlier_flags"] = total
    return out, counts
