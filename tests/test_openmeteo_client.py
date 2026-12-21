from datetime import datetime, timezone

import pytest

from agentweather.config.settings import OpenMeteoConfig
from agentweather.ingestion.openmeteo_client import OpenMeteoClient, parse_archive
from agentweather.ingestion.schemas import OPENMETEO_WEATHER
from agentweather.utils.exceptions import DataValidationError


@pytest.fixture
def om_config():
    return OpenMeteoConfig(
        base_url="https://api.open-meteo.com/v1/forecast",
        archive_base_url="https://archive-api.open-meteo.com",
        timeout_seconds=30,
        max_retries=3,
        past_days=30,
        chunk_days=92,
    )


@pytest.fixture
def om_payload():
    return {
        "hourly": {
            "time": ["2026-12-01T00:00", "2026-12-01T01:00"],
            "temperature_2m": [12.5, 11.8],
            "relative_humidity_2m": [70, 75],
            "precipitation": [0.0, 1.2],
            "weather_code": [1, 61],
            "cloud_cover": [20, 90],
            "pressure_msl": [1018.0, 1017.0],
            "wind_speed_10m": [3.2, 4.1],
            "wind_direction_10m": [180, 190],
        }
    }


def test_parse_archive_rows(city, om_payload):
    rows = parse_archive(om_payload, city)
    assert len(rows) == 2
    first = rows[0]
    assert first["timestamp_utc"] == "2026-12-01T00:00:00Z"
    assert first["temperature_c"] == 12.5
    assert first["wind_speed_ms"] == 3.2
    assert first["precipitation_mm"] == 0.0
    assert first["weather_description"] == "mainly clear"
    assert rows[1]["weather_description"] == "slight rain"
    assert first["source"] == "openmeteo_archive"


def test_parse_archive_rejects_bad_payload(city):
    with pytest.raises(DataValidationError):
        parse_archive({"unexpected": True}, city)


def test_fetch_history_uses_archive_endpoint(city, om_config, fakes, om_payload):
    session = fakes.Session([fakes.Response(200, om_payload)])
    df = OpenMeteoClient(om_config, city, session).fetch_history(
        datetime(2026, 12, 1, tzinfo=timezone.utc),
        datetime(2026, 12, 2, tzinfo=timezone.utc),
    )
    call = session.calls[0]
    assert "archive-api.open-meteo.com" in call["url"]
    params = call["params"]
    assert params["timezone"] == "UTC"
    assert params["wind_speed_unit"] == "ms"
    assert params["start_date"] == "2026-12-01"
    assert params["end_date"] == "2026-12-02"
    assert len(df) == 2
    assert list(df.columns) == list(OPENMETEO_WEATHER.columns)


def test_fetch_history_end_before_start_is_an_error(city, om_config, fakes):
    session = fakes.Session([])
    with pytest.raises(DataValidationError):
        OpenMeteoClient(om_config, city, session).fetch_history(
            datetime(2026, 12, 2, tzinfo=timezone.utc),
            datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
