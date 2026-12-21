"""US EPA AQI for an hourly frame, with the method recorded next to the result.

Averaging used per pollutant (EPA):
  PM2.5, PM10 -> NowCast (hourly "current" AQI), plus the plain 24 h average in `us_aqi_24h_avg`
  O3, CO      -> 8 h rolling mean, needs >= 75 % of the hours
  NO2, SO2    -> 1 h value
Overall AQI = highest valid pollutant sub-index; that pollutant is `us_aqi_dominant`.
Not enough data for a pollutant -> that pollutant is skipped; nothing for any pollutant -> AQI missing.

Output columns
  aqi_sub_<pollutant>  sub-index per pollutant      us_aqi            overall US AQI (NowCast based)
  us_aqi_dominant      pollutant that set the AQI   us_aqi_24h_avg    US AQI using 24 h PM averages
  us_aqi_n_pollutants  how many pollutants fed the AQI (1 = PM only: treat as a lower bound)
  us_aqi_method        text describing the methodology
This is the LOCALLY CALCULATED EPA AQI. AQICN-reported AQI and OpenWeather's 1-5 index are separate things.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from agentweather.features.nowcast import nowcast
from agentweather.features.us_aqi import (
    AQI_POLLUTANTS, AVERAGING_HOURS, MIN_COMPLETENESS, averaged_to_subindex,
)

US_AQI_METHOD = "US EPA AQI; PM2.5/PM10 NowCast, O3/CO 8h mean, NO2/SO2 1h; units ug/m3 converted at 25C 1atm"


def _averaged(pollutant: str, series: pd.Series) -> pd.Series:
    if pollutant in ("pm25", "pm10"):
        return nowcast(series)
    window = AVERAGING_HOURS[pollutant]
    if window == 1:
        return series
    return series.rolling(window, min_periods=int(math.ceil(window * MIN_COMPLETENESS))).mean()


def _combine(subs: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    values = subs.to_numpy(dtype=float)
    valid = ~np.isnan(values)
    filled = np.where(valid, values, -np.inf)
    has_any = valid.any(axis=1)
    pos = filled.argmax(axis=1)
    aqi = np.where(has_any, np.rint(filled[np.arange(len(filled)), pos]), np.nan)
    names = np.array([c.replace("aqi_sub_", "") for c in subs.columns], dtype=object)
    dominant = np.where(has_any, names[pos], None)
    return (pd.Series(aqi, index=subs.index), pd.Series(dominant, index=subs.index, dtype=object),
            pd.Series(valid.sum(axis=1), index=subs.index))


def compute_us_aqi(df: pd.DataFrame) -> pd.DataFrame:
    """Add the US AQI columns to an hourly frame (regular hourly index, pollutants in µg/m³)."""
    out = df.copy()
    present = [p for p in AQI_POLLUTANTS if p in out.columns]
    if not present:
        out["us_aqi"] = np.nan
        return out
    subs, subs_24 = {}, {}
    for p in present:
        s = pd.to_numeric(out[p], errors="coerce")
        subs[f"aqi_sub_{p}"] = averaged_to_subindex(p, _averaged(p, s))
        if p in ("pm25", "pm10"):
            subs_24[f"aqi_sub_{p}"] = averaged_to_subindex(
                p, s.rolling(24, min_periods=int(math.ceil(24 * MIN_COMPLETENESS))).mean())
        else:
            subs_24[f"aqi_sub_{p}"] = subs[f"aqi_sub_{p}"]
    sub_df, sub24_df = pd.DataFrame(subs), pd.DataFrame(subs_24)
    aqi, dominant, n_used = _combine(sub_df)
    aqi24, _, _ = _combine(sub24_df)
    for c in sub_df.columns:
        out[c] = sub_df[c].round(1)
    out["us_aqi"] = aqi
    out["us_aqi_dominant"] = dominant
    out["us_aqi_n_pollutants"] = n_used
    out["us_aqi_24h_avg"] = aqi24
    out["us_aqi_method"] = US_AQI_METHOD
    return out
