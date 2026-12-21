"""Step 3: fill ONLY short gaps, and only where it is physically sensible.

IMPUTATION_POLICY is the documented strategy per column:
  linear      - smooth, continuous quantities: linear interpolation between the last and next real value,
                only when the gap is at most `max_gap_hours` and has real values on BOTH sides.
  none        - never imputed. Precipitation and rain probability are intermittent (a missing hour is NOT
                "no rain", so we never write 0); UV follows the sun, wind direction is circular, and
                a linear fill would be wrong for all of them.
Long gaps stay missing; downstream code must handle NaN honestly.
"""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd

IMPUTATION_POLICY: Dict[str, str] = {
    "temperature_c": "linear", "humidity_pct": "linear", "wind_speed_ms": "linear",
    "pressure_hpa": "linear", "cloud_pct": "linear",
    "pm25": "linear", "pm10": "linear", "no2": "linear", "o3": "linear", "so2": "linear", "co": "linear",
    "precipitation_mm": "none", "rain_probability": "none", "uv_index": "none", "wind_deg": "none",
}


def _fill_short_runs(series: pd.Series, max_gap: int) -> pd.Series:
    """Linear fill of NaN runs with length <= max_gap that have a real value on both sides."""
    values = series.to_numpy(dtype=float).copy()
    isnan = np.isnan(values)
    n = len(values)
    i = 0
    while i < n:
        if not isnan[i]:
            i += 1
            continue
        j = i
        while j < n and isnan[j]:
            j += 1
        length = j - i
        if 0 < i and j < n and length <= max_gap:
            values[i:j] = np.interp(np.arange(i, j), [i - 1, j], [values[i - 1], values[j]])
        i = j
    return pd.Series(values, index=series.index, name=series.name)


def impute_short_gaps(
    df: pd.DataFrame,
    max_gap_hours: int = 3,
    policy: Mapping[str, str] = IMPUTATION_POLICY,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Expects a regular hourly index. Returns (frame with an `n_imputed_fields` count, {col: filled})."""
    out = df.copy()
    filled: Dict[str, int] = {}
    n_imputed = pd.Series(0, index=out.index, dtype=int)
    for col, method in policy.items():
        if col not in out.columns or method != "linear":
            continue
        before = out[col].isna()
        out[col] = _fill_short_runs(out[col], max_gap_hours)
        newly = before & out[col].notna()
        if newly.any():
            filled[col] = int(newly.sum())
            n_imputed += newly.astype(int)
    out["n_imputed_fields"] = n_imputed
    return out, filled
