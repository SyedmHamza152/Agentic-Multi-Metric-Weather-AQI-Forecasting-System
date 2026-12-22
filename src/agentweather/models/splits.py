"""Chronological splits. Never random: the model must be judged on data that comes AFTER what it learned from.

Targets look 24 h ahead, so a gap of `gap_hours` is left between train/validation/test; otherwise the labels
of the last training rows would cover the same hours as the first validation rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    train: pd.DatetimeIndex
    val: pd.DatetimeIndex
    test: pd.DatetimeIndex

    def sizes(self) -> dict:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def chronological_split(origins: pd.DatetimeIndex, train_frac: float, val_frac: float, gap_hours: int) -> Split:
    """Split sorted origins by time into train | gap | validation | gap | test."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be in (0,1) and leave room for a test set")
    ts = pd.DatetimeIndex(origins).sort_values()
    n = len(ts)
    if n < 3:
        return Split(ts[:0], ts[:0], ts[:0])
    cut1 = ts[max(int(n * train_frac) - 1, 0)]
    cut2 = ts[max(int(n * (train_frac + val_frac)) - 1, 0)]
    gap = pd.Timedelta(hours=gap_hours)
    train = ts[ts <= cut1]
    val = ts[(ts > cut1 + gap) & (ts <= cut2)]
    test = ts[ts > cut2 + gap]
    return Split(train, val, test)


def walk_forward_folds(origins: pd.DatetimeIndex, n_splits: int, gap_hours: int,
                       min_train: int = 24) -> Iterator[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Expanding-window folds for hyper-parameter tuning INSIDE the training period.
    Fold i trains on chunks 0..i and validates on chunk i+1 (after a gap). Folds that are too small are skipped."""
    ts = pd.DatetimeIndex(origins).sort_values()
    chunks = np.array_split(np.arange(len(ts)), n_splits + 1)
    gap = pd.Timedelta(hours=gap_hours)
    for i in range(n_splits):
        train_end = ts[chunks[i][-1]] if len(chunks[i]) else None
        val_chunk = ts[chunks[i + 1]] if len(chunks[i + 1]) else ts[:0]
        if train_end is None:
            continue
        train = ts[ts <= train_end]
        # earlier chunks are all included: expanding window
        val = val_chunk[val_chunk > train_end + gap]
        if len(train) >= min_train and len(val) >= 1:
            yield train, val
