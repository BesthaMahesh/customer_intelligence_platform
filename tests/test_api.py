"""Automated tests for Phase 5 FastAPI backend endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import create_app


def test_api_root_and_health() -> None:
    """Verify root and /health endpoints report loaded model and healthy state."""
    app = create_app()
    client = TestClient(app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["model_loaded"] is True

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_api_model_info_and_segments() -> None:
    """Verify /model/info and /segments return real trained model metadata and profiles."""
    app = create_app()
    client = TestClient(app)

    info_resp = client.get("/model/info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["algorithm"] == "KMeans"
    assert info["n_clusters"] >= 2
    assert info["feature_columns"] == ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    seg_resp = client.get("/segments")
    assert seg_resp.status_code == 200
    seg = seg_resp.json()
    assert seg["total_customers"] == 200
    assert len(seg["segments"]) == info["n_clusters"]


def test_api_predict_single_and_batch() -> None:
    """Verify /predict and /predict/batch return valid cluster assignments without fake probs."""
    app = create_app()
    client = TestClient(app)

    single_resp = client.post(
        "/predict",
        json={"age": 25, "annual_income": 40, "spending_score": 75},
    )
    assert single_resp.status_code == 200
    pred = single_resp.json()
    assert isinstance(pred["customer_segment"], int)
    assert len(pred["segment_name"]) > 0
    assert pred["confidence_note"] == "K-Means does not provide calibrated class probabilities."
    assert pred["model_version"] == "1.0.0"

    batch_resp = client.post(
        "/predict/batch",
        json={
            "customers": [
                {"age": 25, "annual_income": 40, "spending_score": 75},
                {"age": 45, "annual_income": 110, "spending_score": 15},
            ]
        },
    )
    assert batch_resp.status_code == 200
    batch_body = batch_resp.json()
    assert batch_body["count"] == 2
    assert len(batch_body["predictions"]) == 2
    assert batch_body["predictions"][0]["customer_segment"] == pred["customer_segment"]


def test_api_rejects_invalid_inputs() -> None:
    """Verify Pydantic validation rejects out-of-range or missing fields with HTTP 422."""
    app = create_app()
    client = TestClient(app)

    invalid_resp = client.post(
        "/predict",
        json={"age": 12, "annual_income": -10, "spending_score": 150},
    )
    assert invalid_resp.status_code == 422

    missing_resp = client.post("/predict", json={"age": 30})
    assert missing_resp.status_code == 422


def test_api_metrics_and_monitoring_summary() -> None:
    """Verify Prometheus /metrics and JSON /monitoring/summary endpoints work."""
    app = create_app()
    client = TestClient(app)

    client.post("/predict", json={"age": 32, "annual_income": 85, "spending_score": 80})

    prom_resp = client.get("/metrics")
    assert prom_resp.status_code == 200
    assert "api_requests_total" in prom_resp.text
    assert "prediction_requests_total" in prom_resp.text

    summary_resp = client.get("/monitoring/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["api_health"]["total_predictions"] >= 1
