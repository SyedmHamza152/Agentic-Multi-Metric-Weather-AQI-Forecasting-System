"""Calendar features from the LOCAL clock (Asia/Karachi), which is what drives daily life in Lahore
(traffic, heating, prayer/work hours), plus cyclical encodings so 23:00 and 00:00 are neighbours."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def add_time_features(
    df: pd.DataFrame, tz: str = "Asia/Karachi", weekend_days: Sequence[int] = (5, 6)
) -> pd.DataFrame:
    """Needs a tz-aware DatetimeIndex. Uses only the timestamp itself, so there is no leakage."""
    out = df.copy()
    local = out.index.tz_convert(tz)
    out["hour"] = local.hour
    out["day_of_week"] = local.dayofweek
    out["day_of_month"] = local.day
    out["month"] = local.month
    out["is_weekend"] = np.isin(local.dayofweek, list(weekend_days)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * (local.month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (local.month - 1) / 12)
    return out


def add_wind_components(df: pd.DataFrame, column: str = "wind_deg") -> pd.DataFrame:
    """Wind direction is circular (359° is next to 1°), so models get sine/cosine instead of raw degrees."""
    out = df.copy()
    rad = np.deg2rad(pd.to_numeric(out[column], errors="coerce"))
    out["wind_dir_sin"] = np.sin(rad)
    out["wind_dir_cos"] = np.cos(rad)
    return out
