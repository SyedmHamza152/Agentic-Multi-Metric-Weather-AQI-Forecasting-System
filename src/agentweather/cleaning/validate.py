"""Step 2: physically impossible values become missing. Real extremes are kept.

These are PHYSICAL limits (a sensor cannot read 900 °C), not statistical ones. Lahore can
legitimately see AQI-500-level PM2.5 (~500 µg/m³) or 100 mm of rain in a day, so limits are generous.
"""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd

PHYSICAL_RANGES: Dict[str, Tuple[float, float]] = {
    "temperature_c": (-50, 60), "humidity_pct": (0, 100), "wind_speed_ms": (0, 120),
    "wind_deg": (0, 360), "precipitation_mm": (0, 500), "rain_probability": (0, 100),
    "uv_index": (0, 20), "pressure_hpa": (850, 1100), "cloud_pct": (0, 100),
    "pm25": (0, 1000), "pm10": (0, 2000), "no2": (0, 5000), "o3": (0, 1500),
    "so2": (0, 5000), "co": (0, 100000),
}


def validate_ranges(
    df: pd.DataFrame, ranges: Mapping[str, Tuple[float, float]] = PHYSICAL_RANGES
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Set out-of-range values to NaN. Returns (frame, {column: how many were set to NaN})."""
    out = df.copy()
    invalid: Dict[str, int] = {}
    for col, (lo, hi) in ranges.items():
        if col not in out.columns:
            continue
        values = pd.to_numeric(out[col], errors="coerce")
        bad = values.notna() & ((values < lo) | (values > hi))
        values = values.mask(bad, np.nan)
        # np.isinf values are also unusable
        values = values.mask(np.isinf(values), np.nan)
        out[col] = values
        if bad.any():
            invalid[col] = int(bad.sum())
    return out, invalid
