# API Documentation — Customer Intelligence & Segmentation API

Base URL (local): `http://localhost:8000`
Interactive OpenAPI / Swagger UI: `http://localhost:8000/docs`

## Endpoints Summary

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Service identification and endpoint directory |
| `GET` | `/health` | Readiness status, model version, uptime, and request counters |
| `GET` | `/model/info` | Active K-Means metadata, hyperparameters, metrics, and centroids |
| `POST` | `/predict` | Single-customer segment prediction |
| `POST` | `/predict/batch` | Batch prediction for 1 to 1,000 customer records |
| `GET` | `/segments` | Cluster profiles, interpretations, and marketing strategies |
| `GET` | `/customers` | Segmented 200-customer dataset (`CustomerID`, features, `Cluster`, `SegmentName`) |
| `GET` | `/monitoring/summary` | JSON service telemetry + latest drift report summary |
| `GET` | `/metrics` | Prometheus metrics in OpenMetrics/text exposition format |

## Endpoint Contracts

### `POST /predict`

Request body:

```json
{
  "age": 25,
  "annual_income": 40,
  "spending_score": 75
}
```

Validation rules (Pydantic):
- `age`: `18 <= age <= 100`
- `annual_income`: `0 <= annual_income <= 500`
- `spending_score`: `1 <= spending_score <= 100`

Example response (`200 OK`):

```json
{
  "customer_segment": 5,
  "segment_name": "Value-Seeking High Spenders",
  "marketing_strategy": "Engage with seasonal flash deals, installment-friendly bundles, and points-based cashback incentives without overextending credit risk.",
  "confidence_note": "K-Means does not provide calibrated class probabilities.",
  "model_version": "1.0.0"
}
```

> **Note:** K-Means is a distance-based unsupervised clustering algorithm; the API intentionally does not emit fabricated confidence percentages.

### `POST /predict/batch`

Request body:

```json
{
  "customers": [
    {"age": 25, "annual_income": 40, "spending_score": 75},
    {"age": 45, "annual_income": 110, "spending_score": 15}
  ]
}
```

### Error Responses

- `422 Unprocessable Entity`: Input field missing or outside permitted numerical ranges.
- `503 Service Unavailable`: Model bundle not loaded at startup.
