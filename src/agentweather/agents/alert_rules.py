"""Load and validate config/alert_rules.yaml. A bad rules file stops the run with a clear error."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import yaml

from agentweather.utils.exceptions import ConfigError

SEVERITIES = ("low", "medium", "high", "critical")
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITIES, start=1)}
KNOWN_METRICS = {"aqi", "temperature", "precipitation", "rain_probability", "humidity", "uv_index",
                 "wind_speed", "wind_direction"}


@dataclass(frozen=True)
class Rule:
    id: str
    metric: str
    comparison: str                      # "gte" or "lte"
    unit: str
    label: str
    levels: Dict[str, Dict[str, float]]  # audience -> {severity: threshold}
    explanation: str
    actions: Dict[str, str]              # audience -> recommended action


@dataclass(frozen=True)
class AlertRules:
    audiences: tuple
    rules: tuple


def load_alert_rules(path: Union[str, Path]) -> AlertRules:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise ConfigError(f"Alert rules file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"Alert rules file is not valid YAML: {exc}") from None
    audiences = tuple(raw.get("settings", {}).get("audiences", ()))
    if not audiences:
        raise ConfigError("alert rules: settings.audiences is required")
    rules: List[Rule] = []
    seen = set()
    for item in raw.get("rules", []):
        rid = item.get("id")
        if not rid or rid in seen:
            raise ConfigError(f"alert rules: missing or duplicate rule id '{rid}'")
        seen.add(rid)
        if item.get("metric") not in KNOWN_METRICS:
            raise ConfigError(f"alert rule {rid}: unknown metric '{item.get('metric')}'")
        cmp_ = item.get("comparison")
        if cmp_ not in ("gte", "lte"):
            raise ConfigError(f"alert rule {rid}: comparison must be gte or lte")
        levels: Dict[str, Dict[str, float]] = {}
        for aud, sev_map in (item.get("audiences") or {}).items():
            if aud not in audiences:
                raise ConfigError(f"alert rule {rid}: unknown audience '{aud}'")
            ordered = [(s, float(sev_map[s])) for s in SEVERITIES if s in sev_map]
            extra = set(sev_map) - set(SEVERITIES)
            if extra or not ordered:
                raise ConfigError(f"alert rule {rid}/{aud}: bad severities {sorted(extra) or '(none given)'}")
            values = [v for _, v in ordered]
            stricter = all(b > a for a, b in zip(values, values[1:])) if cmp_ == "gte" \
                else all(b < a for a, b in zip(values, values[1:]))
            if not stricter:
                raise ConfigError(f"alert rule {rid}/{aud}: thresholds must get stricter with severity")
            levels[aud] = dict(ordered)
        actions = item.get("actions") or {}
        missing = [a for a in levels if a not in actions]
        if missing:
            raise ConfigError(f"alert rule {rid}: no recommended action for audience(s) {missing}")
        rules.append(Rule(rid, item["metric"], cmp_, str(item.get("unit", "")), str(item.get("label", rid)),
                          levels, str(item.get("explanation", "")), {k: str(v) for k, v in actions.items()}))
    if not rules:
        raise ConfigError("alert rules: no rules defined")
    return AlertRules(audiences, tuple(rules))
