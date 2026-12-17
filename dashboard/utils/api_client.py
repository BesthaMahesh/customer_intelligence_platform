"""HTTP client connecting the Streamlit dashboard exclusively to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx

from src.utils.config import load_params


def get_api_base_url() -> str:
    """Resolve FastAPI base URL from environment variable or params.yaml."""
    env_url = os.getenv("API_BASE_URL")
    if env_url:
        raw_url = env_url.rstrip("/")
    else:
        params = load_params()
        raw_url = str(params["dashboard"]["api_base_url"]).rstrip("/")

    # Avoid Windows IPv6 (::1) -> IPv4 (127.0.0.1) Happy Eyeballs fallback delay on localhost
    if raw_url.startswith("http://localhost:"):
        return raw_url.replace("http://localhost:", "http://127.0.0.1:", 1)
    if raw_url == "http://localhost":
        return "http://127.0.0.1"
    return raw_url


class SegmentationAPIClient:
    """Persistent pooled HTTP client for FastAPI customer segmentation endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 5.0) -> None:
        resolved = (base_url or get_api_base_url()).rstrip("/")
        if resolved.startswith("http://localhost:"):
            resolved = resolved.replace("http://localhost:", "http://127.0.0.1:", 1)
        self.base_url = resolved
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def _get(self, path: str) -> dict[str, Any]:
        response = self._client.get(path)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post(path, json=payload)
        response.raise_for_status()
        return response.json()

    def get_health(self) -> dict[str, Any]:
        return self._get("/health")

    def get_model_info(self) -> dict[str, Any]:
        return self._get("/model/info")

    def get_segments(self) -> dict[str, Any]:
        return self._get("/segments")

    def get_customers(self) -> dict[str, Any]:
        return self._get("/customers")

    def get_monitoring_summary(self) -> dict[str, Any]:
        return self._get("/monitoring/summary")

    def predict_customer(
        self,
        age: float,
        annual_income: float,
        spending_score: float,
    ) -> dict[str, Any]:
        return self._post(
            "/predict",
            {
                "age": age,
                "annual_income": annual_income,
                "spending_score": spending_score,
            },
        )
