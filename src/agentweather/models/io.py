"""Create and load models by family name."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Type

from agentweather.config.settings import TrainingConfig
from agentweather.models.base import INFO_FILE, ForecastModel, ModelUnavailable
from agentweather.models.classical import RandomForestModel, RidgeModel
from agentweather.models.lstm import LstmModel
from agentweather.models.statistical import SarimaxModel

FAMILIES: Dict[str, Type[ForecastModel]] = {
    "ridge": RidgeModel, "random_forest": RandomForestModel, "sarimax": SarimaxModel, "lstm": LstmModel,
}


def create_model(family: str, metric: str, cfg: TrainingConfig, horizon: int = 24) -> ForecastModel:
    if family not in FAMILIES:
        raise ValueError(f"unknown model family '{family}' (choose from {sorted(FAMILIES)})")
    return FAMILIES[family](metric, cfg, horizon)


def load_model(path) -> ForecastModel:
    import json
    info = json.loads((Path(path) / INFO_FILE).read_text())
    family = info["family"]
    if family not in FAMILIES:
        raise ModelUnavailable(f"artifact has unknown family '{family}'")
    return FAMILIES[family].load(Path(path))
