"""What we record about every trained model, so it can be audited, compared and reloaded later."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agentweather.utils.exceptions import AgentWeatherError

METADATA_FILE = "model_metadata.json"


@dataclass
class ModelMetadata:
    model_name: str                       # e.g. "aqi_ridge" (one registered model per metric and family)
    target_metric: str                    # aqi, temperature, ...
    model_family: str                     # statistical | ridge | random_forest | lstm | baseline ...
    horizons: List[int]                   # forecast hours this model covers, e.g. [1..24]
    feature_columns: List[str]
    feature_schema: Dict[str, str]        # column -> dtype
    validation_metrics: Dict[str, float]  # measured on validation data only, e.g. {"rmse": 12.3}
    training_config: Dict[str, Any] = field(default_factory=dict)
    data_window_utc: Dict[str, Optional[str]] = field(default_factory=dict)   # {"start": ..., "end": ...}
    training_timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    def validate(self) -> None:
        if not self.model_name or not self.target_metric:
            raise AgentWeatherError("model_name and target_metric are required")
        if not self.horizons:
            raise AgentWeatherError("horizons must not be empty")
        bad = {k: v for k, v in self.validation_metrics.items()
               if not isinstance(v, (int, float)) or not math.isfinite(v)}
        if bad:
            raise AgentWeatherError(f"validation_metrics must be finite numbers; got {bad}")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ModelMetadata":
        return cls(**json.loads(text))
