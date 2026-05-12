"""
test_api.py — Integration tests for the FastAPI churn prediction service.

These tests run BEFORE the Docker image is built in CI (see deploy.yml).
The strategy is "fail fast": if the API is broken, there is no point spending
2–3 minutes building and pushing a broken Docker image. Tests catch the
problem cheaply on a plain Python environment, not inside a container.

Requirements: model artifacts must exist (run setup.sh or train.py first).
"""

import pytest
from fastapi.testclient import TestClient

# TestClient wraps the FastAPI app with httpx, making real HTTP calls
# through the ASGI interface without needing a running server.
from main import app

client = TestClient(app)


def test_root_endpoint():
    """GET / should return 200 with the expected API info keys."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    # Verify all required keys are present (values may vary with version bumps)
    assert "message" in data
    assert "version" in data
    assert "docs" in data


def test_health_endpoint():
    """GET /health is polled by Docker's healthcheck — must return status 'ok'."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_high_risk():
    """
    A customer with all high-risk signals should be flagged as churn=True, High risk.
    Profile: very short tenure, high bill, month-to-month contract, many support calls.
    """
    payload = {
        "tenure": 2,
        "monthly_charges": 90.0,
        "total_charges": 180.0,
        "contract": 0,       # Month-to-month — highest churn risk
        "support_calls": 8,  # Above the >5 threshold used during training
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["churn"] is True
    assert data["risk_level"] == "High"


def test_predict_low_risk():
    """
    A long-tenured customer on a two-year contract with no support issues
    should have a low churn probability.
    """
    payload = {
        "tenure": 60,
        "monthly_charges": 30.0,
        "total_charges": 1800.0,
        "contract": 2,       # Two year — lowest churn risk
        "support_calls": 0,  # No frustration signal
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["risk_level"] == "Low"


def test_invalid_input():
    """
    Pydantic validates inputs against the Field constraints (ge=0 for tenure).
    tenure=-1 is below the minimum; FastAPI should return HTTP 422 Unprocessable Entity.
    This test confirms the validation layer is working — invalid data never
    reaches the model.
    """
    payload = {
        "tenure": -1,   # violates ge=0
        "monthly_charges": 50.0,
        "total_charges": 100.0,
        "contract": 1,
        "support_calls": 2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
