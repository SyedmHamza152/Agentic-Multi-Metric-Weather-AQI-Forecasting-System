"""Step 5: put everything on one regular hourly UTC grid, then add Asia/Karachi display fields."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import pandas as pd

LOCAL_TZ = "Asia/Karachi"  # UTC+05:00, no daylight saving


def to_hourly_grid(
    df: pd.DataFrame,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Index by hourly `timestamp_utc`, inserting empty (NaN) rows for hours with no observation."""
    if df.empty:
        return df.set_index(pd.DatetimeIndex([], tz="UTC", name="timestamp_utc"))
    indexed = df.set_index("timestamp_utc").sort_index()
    start = start or indexed.index.min()
    end = end or indexed.index.max()
    grid = pd.date_range(start, end, freq="h", tz="UTC", name="timestamp_utc")
    return indexed.reindex(grid)


def add_local_time(df: pd.DataFrame, tz: str = LOCAL_TZ) -> pd.DataFrame:
    """Add `timestamp_pkt` as ISO text with its +05:00 offset (text keeps the offset in any store)."""
    out = df.copy()
    local = out.index.tz_convert(tz)
    out["timestamp_pkt"] = [t.isoformat() for t in local]
    return out


def combine_by_priority(
    frames: Sequence[Tuple[str, pd.DataFrame]], fallback: bool = False
) -> pd.DataFrame:
    """Combine same-schema hourly frames (indexed by timestamp_utc) from several sources.

    fallback=False: use the first source that has any data (never mix sources silently).
    fallback=True : hours missing in the first source are taken, whole row, from the next source.
    A `<kind>_source` style column is already carried in each frame's `source` column.
    """
    usable: List[pd.DataFrame] = [f for _, f in frames if f is not None and not f.empty]
    if not usable:
        return pd.DataFrame()
    if not fallback:
        return usable[0]
    combined = usable[0]
    for extra in usable[1:]:
        has_data = combined.drop(columns=["source"], errors="ignore").notna().any(axis=1)
        missing = extra.index.difference(combined.index[has_data])
        combined = pd.concat([combined[has_data], extra.loc[missing]]).sort_index()
    return combined
