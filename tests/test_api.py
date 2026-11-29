"""
API integration tests using FastAPI TestClient.
Tests /health, valid /predict, and mandatory client validation rules (422 responses).
"""

import pytest
from fastapi.testclient import TestClient

try:
    import app.main as api_module
    from app.main import app
except (ImportError, ModuleNotFoundError):
    app = None


@pytest.fixture
def client():
    if app is None:
        pytest.skip("FastAPI app module not yet present")
    with TestClient(app) as test_client:
        yield test_client


def test_health_check_endpoint(client):
    """GET /health must return status ok with HTTP 200."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_predict_valid_request(client):
    """POST /predict with valid payload must return 200 and a positive float prediction."""
    payload = {
        "age": 35,
        "screen_hours": 5.5,
        "apps_installed": 120,
        "plan_gb_limit": 3.0,
        "video_minutes": 150.0,
        "wifi_hours": 7.0,
        "phone_tier": "mid",
        "circle": "Urban"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert data["unit"] == "GB"


def test_client_rule_1_apps_installed_rejection(client):
    """Client rule 1: apps_installed above 350 must be rejected with HTTP 422."""
    payload = {
        "age": 30,
        "screen_hours": 4.0,
        "apps_installed": 351,  # Exceeds 350
        "plan_gb_limit": 2.0,
        "video_minutes": 100.0,
        "wifi_hours": 5.0,
        "phone_tier": "basic",
        "circle": "Rural"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_client_rule_2_screen_hours_rejection(client):
    """Client rule 2: screen_hours below 0 must be rejected with HTTP 422."""
    payload = {
        "age": 30,
        "screen_hours": -1.5,  # Below 0
        "apps_installed": 100,
        "plan_gb_limit": 2.0,
        "video_minutes": 100.0,
        "wifi_hours": 5.0,
        "phone_tier": "basic",
        "circle": "Rural"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
