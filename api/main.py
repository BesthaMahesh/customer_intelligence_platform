"""FastAPI application entrypoint with model startup loading and Prometheus middleware."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Histogram

from api.routes import router
from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def _build_prometheus_metrics() -> tuple[CollectorRegistry, dict[str, Any]]:
    registry = CollectorRegistry()
    metrics = {
        "api_requests_total": Counter(
            "api_requests_total",
            "Total HTTP requests handled by FastAPI.",
            labelnames=["method", "endpoint", "status_code"],
            registry=registry,
        ),
        "prediction_requests_total": Counter(
            "prediction_requests_total",
            "Total customer predictions processed.",
            labelnames=["endpoint"],
            registry=registry,
        ),
        "predictions_by_segment_total": Counter(
            "predictions_by_segment_total",
            "Predicted customer count per segment.",
            labelnames=["segment_id", "segment_name"],
            registry=registry,
        ),
        "api_errors_total": Counter(
            "api_errors_total",
            "Total error responses returned by FastAPI.",
            labelnames=["endpoint", "error_type"],
            registry=registry,
        ),
        "api_request_duration_seconds": Histogram(
            "api_request_duration_seconds",
            "HTTP request latency in seconds.",
            labelnames=["method", "endpoint"],
            registry=registry,
        ),
    }
    return registry, metrics


def load_artifacts_into_app(app: FastAPI) -> None:
    """Load version-compatible model+preprocessor bundle and metadata at startup."""
    params = load_params()
    bundle_rel = os.getenv("MODEL_BUNDLE_PATH", params["artifacts"]["model_bundle_path"])
    meta_rel = os.getenv("MODEL_METADATA_PATH", params["artifacts"]["model_metadata_path"])

    bundle_path = resolve_path(bundle_rel)
    meta_path = resolve_path(meta_rel)

    if bundle_path.exists():
        app.state.model_bundle = joblib.load(bundle_path)
        logger.info("Loaded segmentation bundle from %s", bundle_path)
    else:
        app.state.model_bundle = None
        logger.warning("Model bundle not found at %s; API running in degraded mode.", bundle_path)

    if Path(meta_path).exists():
        app.state.model_metadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    else:
        app.state.model_metadata = {}

    segments_csv = resolve_path(params["data"]["segments_path"])
    if segments_csv.exists():
        seg_df = pd.read_csv(segments_csv)
        app.state.cached_customers_payload = {
            "count": int(len(seg_df)),
            "columns": list(seg_df.columns),
            "records": seg_df.to_dict(orient="records"),
        }
    else:
        app.state.cached_customers_payload = None


def create_app() -> FastAPI:
    """Application factory creating configured FastAPI instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        load_artifacts_into_app(application)
        yield

    app = FastAPI(
        title="Customer Intelligence & Segmentation API",
        description=(
            "Production-oriented K-Means customer segmentation API serving version-compatible "
            "preprocessing and clustering predictions."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    registry, prom_metrics = _build_prometheus_metrics()
    app.state.prom_registry = registry
    app.state.prom_metrics = prom_metrics
    app.state.started_at = time.monotonic()
    app.state.runtime_stats = {
        "total_requests": 0,
        "total_predictions": 0,
        "total_errors": 0,
        "latencies_ms": deque(maxlen=500),
    }

    # Pre-load synchronously as fallback when lifespan is skipped in minimal callers
    load_artifacts_into_app(app)

    @app.middleware("http")
    async def metrics_and_logging_middleware(request: Request, call_next):
        start = time.perf_counter()
        endpoint = request.url.path
        method = request.method
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            duration = time.perf_counter() - start
            app.state.runtime_stats["total_requests"] += 1
            app.state.runtime_stats["total_errors"] += 1
            app.state.prom_metrics["api_errors_total"].labels(
                endpoint=endpoint,
                error_type=type(exc).__name__,
            ).inc()
            app.state.prom_metrics["api_requests_total"].labels(
                method=method,
                endpoint=endpoint,
                status_code="500",
            ).inc()
            app.state.prom_metrics["api_request_duration_seconds"].labels(
                method=method,
                endpoint=endpoint,
            ).observe(duration)
            logger.exception("Unhandled error on %s %s", method, endpoint)
            return JSONResponse(status_code=500, content={"detail": "Internal server error."})

        duration = time.perf_counter() - start
        app.state.runtime_stats["total_requests"] += 1
        app.state.runtime_stats["latencies_ms"].append(duration * 1000.0)
        if status_code >= 400:
            app.state.runtime_stats["total_errors"] += 1
            app.state.prom_metrics["api_errors_total"].labels(
                endpoint=endpoint,
                error_type=f"http_{status_code}",
            ).inc()

        app.state.prom_metrics["api_requests_total"].labels(
            method=method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()
        app.state.prom_metrics["api_request_duration_seconds"].labels(
            method=method,
            endpoint=endpoint,
        ).observe(duration)
        response.headers["X-Process-Time-Ms"] = f"{duration * 1000.0:.2f}"
        return response

    app.include_router(router)
    return app


app = create_app()
