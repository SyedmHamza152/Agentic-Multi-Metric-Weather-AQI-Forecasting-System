"""Common interface of every forecasting model family.

A model is given the full table plus origin times. Inputs come only from rows at or before each origin.
`predict` returns an array (n_origins, horizon) in raw units (degrees, 0-1 probability, ...), NaN where a
forecast cannot be made.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agentweather.config.settings import TrainingConfig
from agentweather.models.codecs import get_codec

INFO_FILE = "model_info.json"


class ModelUnavailable(Exception):
    """A model family cannot run here (package missing or metric not suitable). Reported, never hidden."""


class ForecastModel(ABC):
    family = ""

    def __init__(self, metric: str, cfg: TrainingConfig, horizon: int = 24) -> None:
        self.metric, self.cfg, self.horizon = metric, cfg, horizon
        self.codec = get_codec(metric)
        self.feature_cols: List[str] = []
        self.params: Dict[str, Any] = {}

    @abstractmethod
    def fit(self, table: pd.DataFrame, train_origins: pd.DatetimeIndex) -> Dict[str, Any]:
        """Learn from train_origins only. Returns a dict describing tuning/params."""

    @abstractmethod
    def predict(self, table: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray: ...

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "ForecastModel": ...

    # shared helpers
    def _write_info(self, path: Path, extra: Optional[Dict[str, Any]] = None) -> None:
        path.mkdir(parents=True, exist_ok=True)
        info = {"family": self.family, "metric": self.metric, "horizon": self.horizon,
                "feature_cols": self.feature_cols, "params": self.params, **(extra or {})}
        (path / INFO_FILE).write_text(json.dumps(info, indent=2, default=str))

    @staticmethod
    def _read_info(path: Path) -> Dict[str, Any]:
        return json.loads((Path(path) / INFO_FILE).read_text())
