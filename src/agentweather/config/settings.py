"""Load settings from config/settings.yaml and secrets from environment variables (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, Union

import yaml
from dotenv import load_dotenv

from agentweather.utils.exceptions import ConfigError

# Project root = the folder that contains config/, data/, src/ ...
# AGENTWEATHER_HOME can override this (useful in CI or when the package is not installed with -e).
PROJECT_ROOT = Path(
    os.environ.get("AGENTWEATHER_HOME", Path(__file__).resolve().parents[3])
).resolve()

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


@dataclass(frozen=True)
class CityConfig:
    name: str
    country: str
    latitude: float
    longitude: float
    timezone: str


@dataclass(frozen=True)
class OpenWeatherConfig:
    base_url: str
    timeout_seconds: float
    max_retries: int
    units: str
    use_onecall: bool


@dataclass(frozen=True)
class AQICNConfig:
    base_url: str
    timeout_seconds: float
    max_retries: int
    station_id: Optional[str]


@dataclass(frozen=True)
class OpenAQConfig:
    base_url: str
    timeout_seconds: float
    max_retries: int
    search_radius_m: int
    page_limit: int
    chunk_days: int
    max_locations: int


@dataclass(frozen=True)
class StorageConfig:
    backend: str
    raw_dir: Path
    processed_dir: Path


@dataclass(frozen=True)
class HopsworksConfig:
    """Non-secret Hopsworks settings. The API key itself comes from HOPSWORKS_API_KEY."""
    project: str = "Forecasting_System"
    host: str = "eu-west.cloud.hopsworks.ai"
    port: int = 443
    feature_group_version: int = 1
    max_retries: int = 3
    retry_wait_seconds: float = 2.0


@dataclass(frozen=True)
class OpenMeteoConfig:
    """Hourly weather from Open-Meteo (no API key needed).

    base_url is the forecast API, used for the most recent hours (past_days).
    archive_base_url is the historical reanalysis API, used for deep backfills.
    """
    base_url: str = "https://api.open-meteo.com/v1/forecast"
    archive_base_url: str = "https://archive-api.open-meteo.com"
    timeout_seconds: float = 30.0
    max_retries: int = 3
    past_days: int = 30
    chunk_days: int = 92
    archive_lag_days: int = 5   # ERA5 archive trails real time by ~5 days; newer gaps use the forecast API


@dataclass(frozen=True)
class CleaningConfig:
    max_interpolation_gap_hours: int = 3   # longer gaps stay missing (never invented)
    air_source_priority: Tuple[str, ...] = ("openaq", "openweather")
    air_fallback_to_secondary: bool = False  # mixing air sources row-by-row is opt-in
    weather_source_priority: Tuple[str, ...] = ("openmeteo", "openweather")
    weather_fallback_to_secondary: bool = False


@dataclass(frozen=True)
class ForecastConfig:
    horizon_hours: int = 24
    metrics: Tuple[str, ...] = (
        "aqi", "temperature", "precipitation", "rain_probability",
        "humidity", "uv_index", "wind_speed", "wind_direction",
    )
    lag_hours: Tuple[int, ...] = (1, 3, 6, 12, 24)
    rolling_hours: Tuple[int, ...] = (3, 6, 12, 24)
    rolling_extrema_hours: Tuple[int, ...] = (6, 24)
    rate_of_change_hours: Tuple[int, ...] = (1, 3)
    rolling_min_fraction: float = 0.5
    weekend_days: Tuple[int, ...] = (5, 6)   # Monday=0 ... Sunday=6
    rain_threshold_mm: float = 0.1           # precipitation >= this counts as a rain event
    display_timezone: str = "Asia/Karachi"


@dataclass(frozen=True)
class TrainingConfig:
    """Phase 3: splits, tuning grids, model settings and selection rules."""
    train_frac: float = 0.70
    val_frac: float = 0.15            # the rest is the test set
    gap_hours: int = 24               # purge between splits (targets look 24 h ahead)
    min_train_rows: int = 168         # fewer complete rows than this -> "insufficient_data"
    min_val_rows: int = 48
    min_test_rows: int = 24
    cv_splits: int = 3
    random_seed: int = 42
    families: Tuple[str, ...] = ("ridge", "random_forest", "sarimax", "lstm")
    baseline_margin: float = 0.0      # a model must beat the 24h-ago baseline by this fraction on validation
    replace_margin: float = 0.05      # a challenger must beat the registered model by this fraction
    rain_threshold: float = 0.5       # probability cut-off for precision/recall/F1
    ridge_alphas: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
    rf_n_estimators: int = 200
    rf_max_depth: Tuple[int, ...] = (6, 12)
    rf_min_samples_leaf: Tuple[int, ...] = (3, 10)
    sarimax_order: Tuple[int, ...] = (1, 0, 1)
    sarimax_seasonal_order: Tuple[int, ...] = (1, 0, 0, 24)
    lstm_seq_len: int = 24
    lstm_hidden: int = 32
    lstm_dropout: float = 0.2
    lstm_weight_decay: float = 1e-4
    lstm_lr: float = 1e-3
    lstm_epochs: int = 100
    lstm_patience: int = 10
    lstm_batch_size: int = 32
    lstm_es_frac: float = 0.15        # last part of TRAIN used for early stopping (validation stays untouched)
    registry_backend: str = "local"   # "local" or "hopsworks"
    registry_dir: str = "models/registry"
    report_dir: str = "reports"
    max_feature_age_hours: int = 3    # forecasts refuse to run from older features


@dataclass(frozen=True)
class LLMConfig:
    """Groq (OpenAI-compatible) chat API. Key from GROQ_API_KEY. The model name is configurable because
    hosted model names change over time."""
    enabled: bool = True
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "qwen/qwen3.8-27b"
    timeout_seconds: float = 20.0
    max_retries: int = 2
    backoff_seconds: float = 1.5
    max_retry_after_seconds: float = 30.0
    temperature: float = 0.2
    max_tokens: int = 700


@dataclass(frozen=True)
class DriftConfig:
    live_window_hours: int = 72
    min_live_rows: int = 24
    min_reference_rows: int = 100
    bins: int = 10
    psi_threshold: float = 0.25          # per-feature PSI above this counts as drifted
    feature_breach_fraction: float = 0.20  # data drift if this share of features drifted
    error_window_hours: int = 168
    min_error_pairs: int = 48
    error_ratio_threshold: float = 1.5   # recent error / validation error above this = model drift
    trend_increase_ratio: float = 1.2    # second-half error / first-half error above this = worsening
    request_retraining_on: Tuple[str, ...] = ("model", "data")


@dataclass(frozen=True)
class AgentsConfig:
    ledger_path: str = "data/ledger/forecast_ledger.db"
    alert_rules_path: str = "config/alert_rules.yaml"
    daily_report_hour_local: int = 7
    report_cooldown_hours: int = 6
    significant_severity: str = "high"
    max_retries: int = 2
    retry_wait_seconds: float = 2.0
    llm_explain_alerts: bool = False
    refresh_features: bool = True
    drift: DriftConfig = field(default_factory=DriftConfig)


@dataclass(frozen=True)
class Settings:
    project_root: Path
    city: CityConfig
    openweather: OpenWeatherConfig
    aqicn: AQICNConfig
    openaq: OpenAQConfig
    storage: StorageConfig
    targets: Tuple[str, ...]
    log_level: str
    # repr=False keeps secrets out of logs if a Settings object is ever printed.
    openweather_api_key: Optional[str] = field(default=None, repr=False)
    aqicn_api_token: Optional[str] = field(default=None, repr=False)
    openaq_api_key: Optional[str] = field(default=None, repr=False)
    hopsworks_api_key: Optional[str] = field(default=None, repr=False)
    hopsworks: HopsworksConfig = field(default_factory=HopsworksConfig)
    openmeteo: OpenMeteoConfig = field(default_factory=OpenMeteoConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    agents: AgentsConfig = field(default_factory=AgentsConfig)
    groq_api_key: Optional[str] = field(default=None, repr=False)
    notify_webhook_url: Optional[str] = field(default=None, repr=False)

    def require_hopsworks_key(self) -> str:
        if not self.hopsworks_api_key:
            raise ConfigError("HOPSWORKS_API_KEY is not set. Add it to your .env file.")
        return self.hopsworks_api_key

    def require_openweather_key(self) -> str:
        if not self.openweather_api_key:
            raise ConfigError("OPENWEATHER_API_KEY is not set. Add it to your .env file.")
        return self.openweather_api_key

    def require_aqicn_token(self) -> str:
        if not self.aqicn_api_token:
            raise ConfigError("AQICN_API_TOKEN is not set. Add it to your .env file.")
        return self.aqicn_api_token

    def require_openaq_key(self) -> str:
        if not self.openaq_api_key:
            raise ConfigError("OPENAQ_API_KEY is not set. Add it to your .env file.")
        return self.openaq_api_key


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"settings.yaml: missing or invalid section '{key}'")
    return value


def _tuple(value: Any, default: Tuple, cast=str) -> Tuple:
    if value is None:
        return default
    return tuple(cast(v) for v in value)


def _optional_section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    return value if isinstance(value, Mapping) else {}


def _build_phase2_sections(raw: Mapping[str, Any]):
    """Phase 2 sections are optional: a Phase 1 settings.yaml keeps working."""
    hw, om = _optional_section(raw, "hopsworks"), _optional_section(raw, "openmeteo")
    cl, fc = _optional_section(raw, "cleaning"), _optional_section(raw, "forecast")
    h0, o0, c0, f0 = HopsworksConfig(), OpenMeteoConfig(), CleaningConfig(), ForecastConfig()
    hopsworks = HopsworksConfig(
        project=str(hw.get("project", h0.project)),
        host=str(hw.get("host", h0.host)),
        port=int(hw.get("port", h0.port)),
        feature_group_version=int(hw.get("feature_group_version", h0.feature_group_version)),
        max_retries=int(hw.get("max_retries", h0.max_retries)),
        retry_wait_seconds=float(hw.get("retry_wait_seconds", h0.retry_wait_seconds)),
    )
    openmeteo = OpenMeteoConfig(
        base_url=str(om.get("base_url", o0.base_url)),
        timeout_seconds=float(om.get("timeout_seconds", o0.timeout_seconds)),
        max_retries=int(om.get("max_retries", o0.max_retries)),
        past_days=int(om.get("past_days", o0.past_days)),
        archive_base_url=str(om.get("archive_base_url", o0.archive_base_url)),
        chunk_days=int(om.get("chunk_days", o0.chunk_days)),
        archive_lag_days=int(om.get("archive_lag_days", o0.archive_lag_days)),
    )
    cleaning = CleaningConfig(
        max_interpolation_gap_hours=int(cl.get("max_interpolation_gap_hours", c0.max_interpolation_gap_hours)),
        air_source_priority=_tuple(cl.get("air_source_priority"), c0.air_source_priority),
        air_fallback_to_secondary=bool(cl.get("air_fallback_to_secondary", c0.air_fallback_to_secondary)),
        weather_source_priority=_tuple(cl.get("weather_source_priority"), c0.weather_source_priority),
        weather_fallback_to_secondary=bool(
            cl.get("weather_fallback_to_secondary", c0.weather_fallback_to_secondary)
        ),
    )
    forecast = ForecastConfig(
        horizon_hours=int(fc.get("horizon_hours", f0.horizon_hours)),
        metrics=_tuple(fc.get("metrics"), f0.metrics),
        lag_hours=_tuple(fc.get("lag_hours"), f0.lag_hours, int),
        rolling_hours=_tuple(fc.get("rolling_hours"), f0.rolling_hours, int),
        rolling_extrema_hours=_tuple(fc.get("rolling_extrema_hours"), f0.rolling_extrema_hours, int),
        rate_of_change_hours=_tuple(fc.get("rate_of_change_hours"), f0.rate_of_change_hours, int),
        rolling_min_fraction=float(fc.get("rolling_min_fraction", f0.rolling_min_fraction)),
        weekend_days=_tuple(fc.get("weekend_days"), f0.weekend_days, int),
        rain_threshold_mm=float(fc.get("rain_threshold_mm", f0.rain_threshold_mm)),
        display_timezone=str(fc.get("display_timezone", f0.display_timezone)),
    )
    return hopsworks, openmeteo, cleaning, forecast


def _build_training(raw: Mapping[str, Any]) -> TrainingConfig:
    tr, d = _optional_section(raw, "training"), TrainingConfig()
    out = {}
    for f in d.__dataclass_fields__:
        default = getattr(d, f)
        if f not in tr:
            continue
        v = tr[f]
        if isinstance(default, tuple):
            cast = float if default and isinstance(default[0], float) else (str if default and isinstance(default[0], str) else int)
            out[f] = _tuple(v, default, cast)
        else:
            out[f] = type(default)(v)
    return TrainingConfig(**out)


def _simple(cls, raw: Mapping[str, Any]):
    """Build a flat dataclass from a YAML mapping, keeping defaults for missing keys and the field's type."""
    d, out = cls(), {}
    for f in d.__dataclass_fields__:
        if f not in raw or f == "drift":
            continue
        default, v = getattr(d, f), raw[f]
        if isinstance(default, tuple):
            cast = float if default and isinstance(default[0], float) else (str if (not default or isinstance(default[0], str)) else int)
            out[f] = _tuple(v, default, cast)
        elif isinstance(default, bool):
            out[f] = bool(v)
        else:
            out[f] = type(default)(v)
    return out


def _build_agents(raw: Mapping[str, Any]) -> Tuple[LLMConfig, AgentsConfig]:
    llm = LLMConfig(**_simple(LLMConfig, _optional_section(raw, "llm")))
    ag_raw = _optional_section(raw, "agents")
    drift = DriftConfig(**_simple(DriftConfig, _optional_section(ag_raw, "drift")))
    agents = AgentsConfig(**_simple(AgentsConfig, ag_raw), drift=drift)
    return llm, agents


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_settings(
    config_path: Optional[Union[str, Path]] = None,
    env_file: Optional[Union[str, Path]] = None,
) -> Settings:
    """Read settings.yaml and the .env file, validate them, and return a Settings object."""
    load_dotenv(env_file or PROJECT_ROOT / ".env")  # does nothing if the file does not exist

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except FileNotFoundError:
        raise ConfigError(f"Config file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {exc}") from None

    try:
        city_raw = _section(raw, "city")
        ow_raw = _section(raw, "openweather")
        aq_raw = _section(raw, "aqicn")
        oa_raw = _section(raw, "openaq")
        st_raw = _section(raw, "storage")

        city = CityConfig(
            name=str(city_raw["name"]),
            country=str(city_raw["country"]),
            latitude=float(city_raw["latitude"]),
            longitude=float(city_raw["longitude"]),
            timezone=str(city_raw.get("timezone", "UTC")),
        )
        if not -90 <= city.latitude <= 90 or not -180 <= city.longitude <= 180:
            raise ConfigError("settings.yaml: latitude/longitude out of range")

        station = aq_raw.get("station_id")
        settings = Settings(
            project_root=PROJECT_ROOT,
            city=city,
            openweather=OpenWeatherConfig(
                base_url=str(ow_raw["base_url"]),
                timeout_seconds=float(ow_raw.get("timeout_seconds", 10)),
                max_retries=int(ow_raw.get("max_retries", 3)),
                units=str(ow_raw.get("units", "metric")),
                use_onecall=bool(ow_raw.get("use_onecall", True)),
            ),
            aqicn=AQICNConfig(
                base_url=str(aq_raw["base_url"]),
                timeout_seconds=float(aq_raw.get("timeout_seconds", 10)),
                max_retries=int(aq_raw.get("max_retries", 3)),
                station_id=str(station) if station not in (None, "") else None,
            ),
            openaq=OpenAQConfig(
                base_url=str(oa_raw["base_url"]),
                timeout_seconds=float(oa_raw.get("timeout_seconds", 20)),
                max_retries=int(oa_raw.get("max_retries", 3)),
                search_radius_m=int(oa_raw.get("search_radius_m", 50000)),
                page_limit=int(oa_raw.get("page_limit", 1000)),
                chunk_days=int(oa_raw.get("chunk_days", 31)),
                max_locations=int(oa_raw.get("max_locations", 3)),
            ),
            storage=StorageConfig(
                backend=str(st_raw.get("backend", "csv")).lower(),
                raw_dir=_resolve(PROJECT_ROOT, str(st_raw.get("raw_dir", "data/raw"))),
                processed_dir=_resolve(
                    PROJECT_ROOT, str(st_raw.get("processed_dir", "data/processed"))
                ),
            ),
            targets=tuple(raw.get("targets", [])),
            log_level=os.environ.get("LOG_LEVEL", str(raw.get("log_level", "INFO"))).upper(),
            openweather_api_key=os.environ.get("OPENWEATHER_API_KEY") or None,
            aqicn_api_token=os.environ.get("AQICN_API_TOKEN") or None,
            openaq_api_key=os.environ.get("OPENAQ_API_KEY") or None,
            hopsworks_api_key=os.environ.get("HOPSWORKS_API_KEY") or None,
        )
        hopsworks, openmeteo, cleaning, forecast = _build_phase2_sections(raw)
        settings = replace(
            settings, hopsworks=hopsworks, openmeteo=openmeteo, cleaning=cleaning, forecast=forecast,
            training=_build_training(raw),
            llm=_build_agents(raw)[0], agents=_build_agents(raw)[1],
            groq_api_key=os.environ.get("GROQ_API_KEY") or None,
            notify_webhook_url=os.environ.get("NOTIFY_WEBHOOK_URL") or None,
        )
    except KeyError as exc:
        raise ConfigError(f"settings.yaml: missing required key {exc}") from None
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"settings.yaml: invalid value ({exc})") from None

    return settings
