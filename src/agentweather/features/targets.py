"""Forecast targets: X(t) -> Y(t+1) ... Y(t+24), one column per metric and horizon.

target_<metric>_h<k> = the metric's value k hours AFTER row t (shift(-k) on a regular hourly grid).
Rows without a complete future (the newest 24 hours) are KEPT, with missing targets, because they are
exactly the rows we forecast from. Training code must drop rows whose needed targets are missing;
`target_<metric>_n_horizons` says how many horizons are known for each row.

Metric sources: aqi=us_aqi, temperature=temperature_c, precipitation=precipitation_mm,
rain_probability=rain_occurred (1 if precipitation >= threshold, a model predicts its probability),
humidity=humidity_pct, uv_index=uv_index, wind_speed=wind_speed_ms, wind_direction=wind_deg (degrees).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

TARGET_SOURCE: Dict[str, str] = {
    "aqi": "us_aqi", "temperature": "temperature_c", "precipitation": "precipitation_mm",
    "rain_probability": "rain_occurred", "humidity": "humidity_pct", "uv_index": "uv_index",
    "wind_speed": "wind_speed_ms", "wind_direction": "wind_deg",
}


def add_rain_event(df: pd.DataFrame, threshold_mm: float) -> pd.Series:
    """1.0 if it rained in that hour, 0.0 if not, NaN if precipitation is unknown (never a guess)."""
    p = pd.to_numeric(df["precipitation_mm"], errors="coerce")
    return (p >= threshold_mm).astype(float).where(p.notna())


def build_targets(
    hourly: pd.DataFrame,
    metrics: Sequence[str],
    horizon: int = 24,
    rain_threshold_mm: float = 0.1,
    city: Optional[str] = None,
) -> pd.DataFrame:
    if hourly.empty:
        return pd.DataFrame()
    df = hourly.copy()
    if "precipitation_mm" in df.columns:
        df["rain_occurred"] = add_rain_event(df, rain_threshold_mm)
    cols: Dict[str, pd.Series] = {}
    for metric in metrics:
        src = TARGET_SOURCE.get(metric)
        if src is None:
            raise KeyError(f"unknown forecast metric '{metric}'")
        series = pd.to_numeric(df[src], errors="coerce") if src in df.columns else pd.Series(np.nan, index=df.index)
        known = pd.Series(0, index=df.index, dtype=int)
        for k in range(1, horizon + 1):
            future = series.shift(-k)
            cols[f"target_{metric}_h{k}"] = future
            known += future.notna().astype(int)
        cols[f"target_{metric}_n_horizons"] = known
    out = pd.DataFrame(cols, index=df.index)
    out.insert(0, "timestamp_pkt", df["timestamp_pkt"])
    if city is not None:
        out.insert(0, "city", city)
    return out
