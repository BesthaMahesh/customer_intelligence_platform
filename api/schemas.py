"""Pydantic schemas for FastAPI request validation and response serialization."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CustomerInput(BaseModel):
    """Validated customer feature payload matching API contract."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 25,
                "annual_income": 40,
                "spending_score": 75,
            }
        }
    )

    age: float = Field(..., ge=18, le=100, description="Customer age in years (18-100).")
    annual_income: float = Field(
        ...,
        ge=0,
        le=500,
        description="Annual income in thousands of USD (0-500).",
    )
    spending_score: float = Field(
        ...,
        ge=1,
        le=100,
        description="Mall spending score from 1 to 100.",
    )


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing 1 to 1000 customer records."""

    customers: list[CustomerInput] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    """Single customer segmentation prediction without fabricated probabilities."""

    customer_segment: int
    segment_name: str
    marketing_strategy: str
    confidence_note: str
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Batch customer segmentation predictions."""

    count: int
    model_version: str
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service and model readiness health payload."""

    status: str
    model_loaded: bool
    model_version: str | None
    uptime_seconds: float
    total_requests: int
    total_predictions: int
    total_errors: int


class ModelInfoResponse(BaseModel):
    """Metadata and evaluation summary for the loaded segmentation model."""

    model_name: str
    model_version: str
    algorithm: str
    n_clusters: int
    feature_columns: list[str]
    scaling_method: str
    trained_at_utc: str
    meets_selection_criteria: bool
    metrics: dict[str, Any]
    centroids_original: dict[str, Any]
