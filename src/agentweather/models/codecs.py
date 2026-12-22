"""How each metric's 24 future values are encoded for a model and decoded back.

Wind direction is circular (359 deg is next to 1 deg), so a model predicts sin and cos of the angle and the
angle is rebuilt with atan2. Rain probability is a probability: predictions are clipped to [0, 1].
Everything else is predicted as is.
"""
from __future__ import annotations

import numpy as np

# metric -> (target source name, display unit, valid range used to validate forecasts)
METRIC_RANGES = {
    "aqi": (0.0, 500.0), "temperature": (-50.0, 60.0), "precipitation": (0.0, 500.0),
    "rain_probability": (0.0, 100.0), "humidity": (0.0, 100.0), "uv_index": (0.0, 20.0),
    "wind_speed": (0.0, 120.0), "wind_direction": (0.0, 360.0),
}
METRIC_UNITS = {"aqi": "US AQI", "temperature": "°C", "precipitation": "mm", "rain_probability": "%",
                "humidity": "%", "uv_index": "index", "wind_speed": "m/s", "wind_direction": "degrees"}


class TargetCodec:
    n_components = 1

    def encode(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=float)

    def decode(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float)


class ProbabilityCodec(TargetCodec):
    def decode(self, z: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(z, dtype=float), 0.0, 1.0)


class CircularCodec(TargetCodec):
    n_components = 2

    def encode(self, y: np.ndarray) -> np.ndarray:
        rad = np.deg2rad(np.asarray(y, dtype=float))
        return np.concatenate([np.sin(rad), np.cos(rad)], axis=1)

    def decode(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        h = z.shape[1] // 2
        return np.rad2deg(np.arctan2(z[:, :h], z[:, h:])) % 360.0


def get_codec(metric: str) -> TargetCodec:
    if metric == "wind_direction":
        return CircularCodec()
    if metric == "rain_probability":
        return ProbabilityCodec()
    return TargetCodec()
