"""Integration tests for FastAPI prediction, batch, and metadata endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from attrition_predictor.api.main import app
from attrition_predictor.config import DEFAULT_FEATURE_VALUES
from attrition_predictor.models.predict import AttritionPredictor


def test_api_endpoints_with_loaded_predictor(test_predictor: AttritionPredictor) -> None:
    app.state.predictor = test_predictor
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["model_loaded"] is True

    info = client.get("/model-info")
    assert info.status_code == 200
    assert "selected_model" in info.json()

    pred = client.post("/predict?top_n=5", json=DEFAULT_FEATURE_VALUES)
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["attrition_probability"] <= 1.0
    assert len(body["top_factors"]) == 5

    batch = client.post(
        "/predict/batch",
        json={"employees": [DEFAULT_FEATURE_VALUES, {**DEFAULT_FEATURE_VALUES, "OverTime": "Yes"}]},
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2
    assert len(batch.json()["predictions"]) == 2


def test_api_rejects_out_of_range_employee_age(test_predictor: AttritionPredictor) -> None:
    app.state.predictor = test_predictor
    client = TestClient(app)
    bad_payload = {**DEFAULT_FEATURE_VALUES, "Age": 10}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
