from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import (
    PREDICTIONS_PATH,
    app,
)

client = TestClient(app)


VALID_PAYLOAD = {
    "pm2_5": 25.0,
    "pm10": 60.0,
    "temperature_2m": 32.0,
    "relative_humidity_2m": 25.0,
    "wind_speed_10m": 12.0,
    "hour": 12,
    "day_of_week": 2,
    "pm2_5_lag_1": 24.0,
    "pm2_5_lag_3": 22.0,
    "pm2_5_rolling_mean_6": 23.0,
}


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "ok"
    assert result["model_loaded"] is True


def test_model_info_endpoint() -> None:
    response = client.get("/model-info")

    assert response.status_code == 200

    result = response.json()

    assert "model_version" in result
    assert "threshold" in result
    assert "model_type" in result
    assert "features" in result

    assert 0 <= result["threshold"] <= 1
    assert len(result["features"]) == 10


def test_valid_prediction() -> None:
    response = client.post(
        "/predict",
        json=VALID_PAYLOAD,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["probability"] <= 1
    assert result["risk_level"] in [
        "normal",
        "high",
    ]

    assert isinstance(
        result["request_id"],
        str,
    )

    assert result["request_id"] != ""
    assert "model_version" in result
    assert "threshold" in result


def test_incomplete_prediction_payload() -> None:
    response = client.post(
        "/predict",
        json={
            "pm2_5": 25.0,
        },
    )

    assert response.status_code == 422


def test_negative_pm2_5_is_rejected() -> None:
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload["pm2_5"] = -1.0

    response = client.post(
        "/predict",
        json=invalid_payload,
    )

    assert response.status_code == 422


def test_invalid_hour_is_rejected() -> None:
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload["hour"] = 24

    response = client.post(
        "/predict",
        json=invalid_payload,
    )

    assert response.status_code == 422


def test_invalid_day_of_week_is_rejected() -> None:
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload["day_of_week"] = 7

    response = client.post(
        "/predict",
        json=invalid_payload,
    )

    assert response.status_code == 422


def test_invalid_humidity_is_rejected() -> None:
    invalid_payload = VALID_PAYLOAD.copy()
    invalid_payload[
        "relative_humidity_2m"
    ] = 120.0

    response = client.post(
        "/predict",
        json=invalid_payload,
    )

    assert response.status_code == 422


def test_prediction_log_is_created() -> None:
    response = client.post(
        "/predict",
        json=VALID_PAYLOAD,
    )

    assert response.status_code == 200
    assert Path(PREDICTIONS_PATH).exists()

    file_content = Path(
        PREDICTIONS_PATH
    ).read_text(encoding="utf-8")

    assert "request_id" in file_content
    assert "probability" in file_content
    assert "prediction" in file_content
    assert "timestamp" in file_content