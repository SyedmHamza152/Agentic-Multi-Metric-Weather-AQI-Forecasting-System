"""EPA NowCast for PM2.5 and PM10 (the hourly "current air quality" concentration AirNow reports).

Rules (EPA Technical Assistance Document for the Reporting of Daily Air Quality):
  - Use up to the last 12 hours (current hour = i0, previous hour = i1 ...).
  - At least 2 of the 3 most recent hours must have valid data, otherwise no NowCast.
  - w = cmin / cmax over the valid hours in the window; if w < 0.5 then w = 0.5.
  - NowCast = sum(w**i * c_i) / sum(w**i) over valid hours.
Ozone NowCast is NOT implemented; ozone uses the 8-hour average (see aqi_calc).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_HOURS = 12
RECENT_HOURS = 3
MIN_RECENT_VALID = 2


def nowcast(hourly: pd.Series) -> pd.Series:
    """NowCast concentration for a regular hourly series (same units out as in). Missing if not computable."""
    values = hourly.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for t in range(len(values)):
        lo = max(0, t - WINDOW_HOURS + 1)
        window = values[lo:t + 1][::-1]            # index 0 = current hour, 1 = one hour ago ...
        valid = ~np.isnan(window)
        if valid[:RECENT_HOURS].sum() < MIN_RECENT_VALID:
            continue
        c = window[valid]
        i = np.nonzero(valid)[0]
        cmax = c.max()
        if cmax <= 0:
            out[t] = 0.0
            continue
        w = max(c.min() / cmax, 0.5)
        weights = w ** i
        out[t] = float((weights * c).sum() / weights.sum())
    return pd.Series(out, index=hourly.index, name=hourly.name)
