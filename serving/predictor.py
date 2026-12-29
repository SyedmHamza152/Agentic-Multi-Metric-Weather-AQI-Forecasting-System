"""Hopsworks serving predictor for AgentWeather multi-horizon forecasting models.

Each registered model artifact contains:
  - pipeline.joblib  : sklearn Pipeline (impute -> [scale] -> ridge/random_forest),
                       input = one row of engineered features, output = flat 24*horizon_components vector
  - model_info.json  : {"metric", "horizon", "feature_cols", "family", "params"}

The client sends the latest engineered feature row as a JSON object; missing
columns are sent as null and filled by the pipeline's imputer. The response is
the decoded 24-hour forecast for the metric (rain_probability in percent,
wind_direction in degrees 0-360).
"""
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd


def _load_file(name):
    for root in (os.environ.get("MODEL_FILES_PATH"),
                 os.environ.get("ARTIFACT_FILES_PATH"),
                 "/mnt/models", "/mnt/artifacts"):
        if root:
            hits = glob.glob(f"{root}/**/{name}", recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found under the model/artifact mounts")


METRIC_RANGES = {
    "aqi": (0.0, 500.0), "temperature": (-50.0, 60.0), "precipitation": (0.0, 500.0),
    "rain_probability": (0.0, 100.0), "humidity": (0.0, 100.0), "uv_index": (0.0, 20.0),
    "wind_speed": (0.0, 120.0), "wind_direction": (0.0, 360.0),
}


class Predict:
    def __init__(self):
        self.pipe = joblib.load(_load_file("pipeline.joblib"))
        with open(_load_file("model_info.json"), "r", encoding="utf-8") as fh:
            info = json.load(fh)
        self.feature_cols = list(info["feature_cols"])
        self.metric = info["metric"]
        self.horizon = int(info["horizon"])

    def _decode(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float).reshape(1, -1)
        if self.metric == "wind_direction":
            h = z.shape[1] // 2
            out = np.rad2deg(np.arctan2(z[:, :h], z[:, h:])) % 360.0
        elif self.metric == "rain_probability":
            out = np.clip(z, 0.0, 1.0) * 100.0      # probability -> percent
        else:
            out = z
        lo, hi = METRIC_RANGES.get(self.metric, (float("-inf"), float("inf")))
        return np.clip(out, lo, hi)

    def predict(self, inputs):
        """inputs: list of dicts of engineered feature values (one row each)."""
        rows = []
        for item in inputs:
            feat = item.get("inputs", item) if isinstance(item, dict) else {}
            rows.append({c: feat.get(c) for c in self.feature_cols})
        X = pd.DataFrame(rows, columns=self.feature_cols)
        preds = self.pipe.predict(X)
        results = [self._decode(p)[0].tolist() for p in preds]
        return {"predictions": results}
