# System Architecture — Customer Intelligence Platform

## Overview

The **Customer Intelligence & Segmentation Platform** is structured as a modular, reproducible ML and MLOps system separating data engineering, validation, training, experiment tracking, model serving, interactive analytics, orchestration, and observability.

## Architecture Diagram

```mermaid
flowchart LR
    Raw["Mall_Customers.csv (200 rows)"] --> Ingest["Phase 1: Ingestion (Pandas + Polars + PyArrow)"]
    Ingest --> Parquet["data/processed/customers.parquet"]
    Parquet --> Validate["Phase 2: Quality Suite (19 Expectations + Outlier Diagnostics)"]
    Validate -->|"Pass"| ValidData["customers_validated.parquet & reference_customers.parquet"]
    Validate -->|"Fail (Halts Pipeline)"| Stop["DataValidationError"]
    ValidData --> Prep["Preprocessing & Feature Engineering (StandardScaler / RobustScaler)"]
    Prep --> Train["Phase 3: K-Means Grid + Optuna + Stability Evaluation"]
    Train --> Bundle["segmentation_bundle.joblib (Model + Fitted Scaler)"]
    Train --> Reports["model_evaluation.json & cluster_profiles.csv & Plots"]
    Train --> MLflow["Phase 4: MLflow Tracking & Model Registry (SQLite)"]
    Bundle --> API["Phase 5: FastAPI Backend (:8000)"]
    API -->|"HTTP / JSON"| Dashboard["Phase 6: Streamlit + Plotly Dashboard (:8501)"]
    API -->|"GET /metrics"| Prom["Prometheus (:9090)"]
    Prom --> Grafana["Grafana (:3000)"]
    ValidData --> Drift["Evidently + Statistical Drift Monitor"]
    Drift -->|"drift_report.json"| API
    Prefect["Prefect 3 Orchestration Flow"] -.-> Ingest
    Prefect -.-> Validate
    Prefect -.-> Prep
    Prefect -.-> Train
    Prefect -.-> MLflow
```

## Key Design Decisions

1. **Training-Serving Parity:** `segmentation_bundle.joblib` couples the fitted `RobustScaler` `ColumnTransformer` pipeline with the fitted `KMeans` estimator so FastAPI applies identical transformations at inference time.
2. **Validation Gate:** Downstream preprocessing and model training are blocked if any schema, missingness, uniqueness, or numerical range expectation fails.
3. **API-Driven Dashboard:** Streamlit communicates exclusively over HTTP with FastAPI (`SegmentationAPIClient`) rather than loading an independent model copy.
4. **Non-Hardcoded Profiling:** Segment names and marketing strategies are derived from observed cluster centroids and quantile thresholds after model fitting.
5. **Lightweight Local MLOps:** SQLite-backed MLflow, local Prefect flow execution, and CPU-only Scikit-learn run comfortably within 12 GB RAM on Windows.
