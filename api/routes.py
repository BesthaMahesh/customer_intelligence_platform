"""FastAPI route definitions, inference helpers, and telemetry endpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from src.inference import predict_from_bundle
from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _to_model_dataframe(customers: list[CustomerInput], feature_columns: list[str]) -> pd.DataFrame:
    """Convert Pydantic customer inputs into a DataFrame matching exact feature ordering."""
    rows = [
        {
            "Age": float(c.age),
            "Annual Income (k$)": float(c.annual_income),
            "Spending Score (1-100)": float(c.spending_score),
        }
        for c in customers
    ]
    df = pd.DataFrame(rows)
    return df[feature_columns]


def _get_loaded_bundle(request: Request) -> dict[str, Any]:
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Segmentation model bundle is not loaded. Run training pipeline first.",
        )
    return bundle


@router.get("/", summary="Service overview")
def root(request: Request) -> dict[str, Any]:
    """Return service identification and available API endpoints."""
    bundle = getattr(request.app.state, "model_bundle", None)
    return {
        "service": "Customer Intelligence & Segmentation API",
        "version": bundle.get("model_version", "1.0.0") if bundle else "unavailable",
        "model_loaded": bundle is not None,
        "endpoints": [
            "/health",
            "/model/info",
            "/predict",
            "/predict/batch",
            "/segments",
            "/customers",
            "/monitoring/summary",
            "/metrics",
            "/docs",
        ],
    }


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(request: Request) -> HealthResponse:
    """Report API readiness, uptime, and live request counters."""
    state = request.app.state
    bundle = getattr(state, "model_bundle", None)
    started_at = getattr(state, "started_at", time.monotonic())
    stats = state.runtime_stats
    return HealthResponse(
        status="healthy" if bundle is not None else "degraded",
        model_loaded=bundle is not None,
        model_version=str(bundle.get("model_version")) if bundle else None,
        uptime_seconds=round(time.monotonic() - started_at, 2),
        total_requests=int(stats["total_requests"]),
        total_predictions=int(stats["total_predictions"]),
        total_errors=int(stats["total_errors"]),
    )


@router.get("/model/info", response_model=ModelInfoResponse, summary="Loaded model metadata")
def model_info(request: Request) -> ModelInfoResponse:
    """Return version, hyperparameters, metrics, and centroids of the active model."""
    bundle = _get_loaded_bundle(request)
    metadata = getattr(request.app.state, "model_metadata", {}) or {}
    return ModelInfoResponse(
        model_name=str(metadata.get("model_name", "customer_segmentation_kmeans")),
        model_version=str(bundle.get("model_version", "1.0.0")),
        algorithm="KMeans",
        n_clusters=int(bundle["n_clusters"]),
        feature_columns=list(bundle["feature_columns"]),
        scaling_method=str(bundle["scaling_method"]),
        trained_at_utc=str(bundle.get("trained_at_utc", "")),
        meets_selection_criteria=bool(metadata.get("meets_selection_criteria", True)),
        metrics=dict(bundle.get("metrics", {})),
        centroids_original={str(k): v for k, v in bundle.get("centroids_original", {}).items()},
    )


@router.post("/predict", response_model=PredictionResponse, summary="Predict single customer")
def predict_customer(payload: CustomerInput, request: Request) -> PredictionResponse:
    """Assign a single customer to a trained K-Means segment using identical preprocessing."""
    bundle = _get_loaded_bundle(request)
    state = request.app.state

    input_df = _to_model_dataframe([payload], list(bundle["feature_columns"]))
    preds = predict_from_bundle(bundle, input_df)
    pred = preds[0]

    state.runtime_stats["total_predictions"] += 1
    state.prom_metrics["prediction_requests_total"].labels(endpoint="/predict").inc()
    state.prom_metrics["predictions_by_segment_total"].labels(
        segment_id=str(pred["customer_segment"]),
        segment_name=pred["segment_name"],
    ).inc()

    return PredictionResponse(**pred)


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Predict batch of customers",
)
def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    """Assign a batch of customers to trained K-Means segments."""
    bundle = _get_loaded_bundle(request)
    state = request.app.state

    input_df = _to_model_dataframe(payload.customers, list(bundle["feature_columns"]))
    preds = predict_from_bundle(bundle, input_df)

    state.runtime_stats["total_predictions"] += len(preds)
    state.prom_metrics["prediction_requests_total"].labels(endpoint="/predict/batch").inc(len(preds))
    for pred in preds:
        state.prom_metrics["predictions_by_segment_total"].labels(
            segment_id=str(pred["customer_segment"]),
            segment_name=pred["segment_name"],
        ).inc()

    return BatchPredictionResponse(
        count=len(preds),
        model_version=str(bundle.get("model_version", "1.0.0")),
        predictions=[PredictionResponse(**p) for p in preds],
    )


@router.get("/segments", summary="Get customer segment profiles")
def get_segments(request: Request) -> dict[str, Any]:
    """Return cluster profiles, business interpretations, and summary statistics."""
    bundle = _get_loaded_bundle(request)
    profiles = list(bundle["segment_profiles"].values())
    total_customers = sum(int(p.get("customer_count", 0)) for p in profiles)
    return {
        "model_version": str(bundle.get("model_version", "1.0.0")),
        "n_clusters": int(bundle["n_clusters"]),
        "total_customers": total_customers,
        "segments": profiles,
    }


@router.get("/customers", summary="Get segmented customer dataset")
def get_segmented_customers(request: Request) -> dict[str, Any]:
    """Serve segmented customer records so the dashboard reads data from FastAPI."""
    cached = getattr(request.app.state, "cached_customers_payload", None)
    if cached is not None:
        return cached

    params = load_params()
    segments_path = resolve_path(params["data"]["segments_path"])
    if not segments_path.exists():
        raise HTTPException(status_code=404, detail="Segmented dataset not found.")

    df = pd.read_csv(segments_path)
    payload = {
        "count": int(len(df)),
        "columns": list(df.columns),
        "records": df.to_dict(orient="records"),
    }
    request.app.state.cached_customers_payload = payload
    return payload


@router.get("/monitoring/summary", summary="Get JSON telemetry and drift monitoring summary")
def monitoring_summary(request: Request) -> dict[str, Any]:
    """Return live API counters plus the latest Evidently/statistical drift report if present."""
    params = load_params()
    state = request.app.state
    bundle = getattr(state, "model_bundle", None)
    drift_path = Path(resolve_path(params["monitoring"]["drift_report_json_path"]))

    drift_report: dict[str, Any] | None = None
    if drift_path.exists():
        drift_report = json.loads(drift_path.read_text(encoding="utf-8"))

    latencies = state.runtime_stats["latencies_ms"]
    avg_latency_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

    return {
        "api_health": {
            "status": "healthy" if bundle is not None else "degraded",
            "uptime_seconds": round(time.monotonic() - state.started_at, 2),
            "total_requests": int(state.runtime_stats["total_requests"]),
            "total_predictions": int(state.runtime_stats["total_predictions"]),
            "total_errors": int(state.runtime_stats["total_errors"]),
            "avg_latency_ms": avg_latency_ms,
        },
        "model_status": {
            "model_version": str(bundle.get("model_version")) if bundle else None,
            "trained_at_utc": str(bundle.get("trained_at_utc")) if bundle else None,
            "metrics": bundle.get("metrics", {}) if bundle else {},
        },
        "drift_report_available": drift_report is not None,
        "drift_report": drift_report,
    }


@router.get("/metrics", summary="Prometheus metrics endpoint")
def prometheus_metrics(request: Request) -> Response:
    """Expose Prometheus metrics in standard OpenMetrics/text exposition format."""
    registry = request.app.state.prom_registry
    return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
