# Customer Intelligence & Segmentation Platform

An end-to-end, modular, reproducible Machine Learning and MLOps platform for retail customer segmentation built with **Python 3.12**, **Scikit-learn**, **MLflow**, **FastAPI**, **Streamlit**, **Evidently**, **Prometheus/Grafana**, **Prefect**, **DVC**, **Docker Compose**, and **GitHub Actions**.

---

## 1. Project Introduction

The **Customer Intelligence Platform** transforms raw retail customer records into actionable customer segments through a validated data engineering pipeline, systematic K-Means experimentation, versioned model registration, an HTTP inference API, an interactive analytics dashboard, and automated drift and service monitoring.

## 2. Business Problem

A retail organization maintains demographic and spending information for **200 mall customers** and needs a structured, data-driven way to understand purchasing and spending diversity across its customer base without relying on manual heuristics or fabricated customer labels.

## 3. Project Objectives

1. Identify **high-value customers** (high income and high spending score).
2. Identify **high-income customers with low spending** (untapped wallet share).
3. Identify **customers with high spending and lower income**.
4. Understand customer demographics (`Age`, `Gender`) and spending behaviour.
5. Generate data-driven, interpretable customer segment profiles.
6. Support targeted marketing decisions for each cluster.
7. Provide an interactive enterprise dashboard connected to a live FastAPI backend.

## 4. Dataset Description

- **Source:** `data/raw/Mall_Customers.csv` (200 records, 5 columns, 0 missing values, 0 duplicates).
- **Schema:** `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`.
- See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for exact observed ranges, statistics, and outlier diagnostics.

## 5. Input and Output Explanation

- **Model Inputs (`POST /predict`):**
  - `age` (`18–100`)
  - `annual_income` (`0–500` k$)
  - `spending_score` (`1–100`)
- **Excluded from Numerical Clustering:** `CustomerID` (unique identifier) and `Gender` (retained for demographic segment profiling).
- **Model Outputs:**
  - `customer_segment`: Integer cluster ID assigned by K-Means.
  - `segment_name`: Descriptive segment name derived from actual cluster centroids.
  - `marketing_strategy`: Targeted marketing guidance for the segment.
  - `confidence_note`: `"K-Means does not provide calibrated class probabilities."`
  - `model_version`: Active model version (`1.0.0`).

## 6. K-Means Algorithm Explanation

K-Means partitions $N$ observations in scaled feature space into $K$ clusters by minimizing within-cluster sum of squared distances (inertia) around cluster centroids. Because K-Means uses Euclidean distance, feature scaling (`StandardScaler` vs `RobustScaler`) is critical. Cluster IDs have no inherent meaning; descriptive names are assigned only after inspecting the resulting centroids in original units.

## 7. System Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full Mermaid architecture diagram and design rationale.

## 8. Technology Stack

- **Data Engineering:** Pandas, NumPy, Polars, PyArrow, Parquet
- **Validation:** Explicit 19-expectation schema, uniqueness, range, and outlier diagnostic suite
- **ML & Optimization:** Scikit-learn (`KMeans`, `StandardScaler`, `RobustScaler`), Optuna
- **Experiment Tracking & Registry:** MLflow (`sqlite:///mlflow.db`)
- **Backend & Frontend:** FastAPI, Pydantic, Uvicorn, Streamlit, Plotly
- **Monitoring:** Evidently, SciPy KS-test & PSI, Prometheus, Grafana
- **Orchestration & Versioning:** Prefect 3, DVC, Git
- **Infrastructure & CI/CD:** Docker, Docker Compose, GitHub Actions, Pytest, Ruff

## 9. Repository Structure

```text
customer-intelligence-platform/
├── api/                    # FastAPI app, Pydantic schemas, routes, Prometheus metrics
├── artifacts/
│   ├── models/             # Saved bundle (model + preprocessor) and metadata JSON
│   ├── plots/              # Elbow, Silhouette, scatter, centroid, and profile plots
│   └── reports/            # Ingestion, quality, scaling, evaluation, profile, drift reports
├── dashboard/              # Streamlit 6-page dashboard + Plotly charts + FastAPI client
├── data/
│   ├── raw/                # Immutable Mall_Customers.csv
│   ├── processed/          # Ingested & validated Parquet datasets + metadata.json
│   ├── features/           # Engineered feature Parquet & customer_segments.csv
│   └── reference/          # Reference Parquet baseline for drift monitoring
├── infrastructure/         # Dockerfile.api, Dockerfile.dashboard, docker-compose.yml
├── monitoring/             # drift_config.yaml, prometheus.yml, Grafana dashboard JSON
├── notebooks/              # 6 structured exploration & modeling notebooks
├── orchestration/          # Prefect 3 end-to-end workflow (flows.py)
├── src/
│   ├── ingestion/          # Phase 1 CSV -> Parquet ingestion + SHA-256 verification
│   ├── validation/         # Phase 2 quality checks & outlier diagnostics
│   ├── features/           # Feature selection & AgeGroup derivation
│   ├── preprocessing/      # StandardScaler / RobustScaler pipelines & comparison
│   ├── training/           # Grid search (K=2..10), Optuna study, final training
│   ├── evaluation/         # Clustering metrics, stability ARI, profiling, 8 plots
│   ├── registry/           # MLflow experiment logging & model registry approval gate
│   ├── monitoring/         # Evidently + KS/PSI + segment drift monitoring
│   └── utils/              # params.yaml loader & logging setup
├── tests/                  # Pytest suite (ingestion, validation, preprocessing, model, API, monitoring)
├── dvc.yaml                # Reproducible DVC pipeline stages
├── params.yaml             # Central configuration
├── pyproject.toml          # Pytest and Ruff settings
├── requirements.txt        # Runtime dependencies
└── requirements-dev.txt    # Runtime + testing/lint/DVC dependencies
```

## 10. Installation Instructions (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

## 11. Configuration Instructions

- All dataset paths, schema bounds, feature lists, candidate `K` values (`2..10`), random seed (`42`), selection thresholds, MLflow settings, and monitoring paths live in [params.yaml](params.yaml).
- Runtime overrides (`API_BASE_URL`, `MLFLOW_TRACKING_URI`, `MODEL_BUNDLE_PATH`, `LOG_LEVEL`) can be configured in `.env` based on [.env.example](.env.example).

## 12. Data Pipeline Execution

Run individual stages:

```powershell
python -m src.ingestion.ingestion
python -m src.validation.validate_data
python -m src.preprocessing.preprocess
```

Or run the entire orchestrated pipeline with Prefect:

```powershell
python -m orchestration.flows
```

Or reproduce with DVC:

```powershell
dvc repro
```

## 13. Model Training

```powershell
python -m src.training.train
```

Outputs saved to `artifacts/models/`, `artifacts/plots/`, `artifacts/reports/`, and `data/features/customer_segments.csv`.

## 14. MLflow Experiment Tracking

Run training + MLflow tracking and model registration:

```powershell
python -m src.registry.model_registry
```

Launch the MLflow UI locally (`http://localhost:5000`):

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## 15. API Execution

Start FastAPI on port `8000`:

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Interactive Swagger docs: `http://localhost:8000/docs`. See [API_DOCUMENTATION.md](API_DOCUMENTATION.md).

## 16. Dashboard Execution

With FastAPI running on port `8000`, start Streamlit in another terminal:

```powershell
streamlit run dashboard/app.py --server.port 8501
```

Open `http://localhost:8501` to access all 6 pages (`Executive Overview`, `Customer Segmentation`, `Customer Analytics`, `Customer Profiling`, `Customer Segment Prediction`, and `Model Monitoring`).

## 17. Docker Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for full details. Quick start for FastAPI + Streamlit:

```powershell
docker compose -f infrastructure/docker-compose.yml up --build
```

## 18. Monitoring Instructions

Run data and feature drift monitoring against `data/reference/reference_customers.parquet`:

```powershell
python -m src.monitoring.drift_monitor
```

This generates `artifacts/reports/drift_report.json` (surfaced in FastAPI `/monitoring/summary` and Streamlit Page 6) and `artifacts/reports/drift_report.html` (Evidently report).

To enable Prometheus (`:9090`) and Grafana (`:3000`):

```powershell
docker compose -f infrastructure/docker-compose.yml --profile monitoring up --build
```

## 19. Testing Instructions

Run linter and unit/API/monitoring tests:

```powershell
ruff check src api dashboard orchestration tests
pytest -v
```

## 20. Model Evaluation Results

Full results are recorded in [MODEL_CARD.md](MODEL_CARD.md) and `artifacts/reports/model_evaluation.json`:
- **Selected Model:** Primary 3-feature (`Age`, `Annual Income (k$)`, `Spending Score (1-100)`), `RobustScaler`, `KMeans(n_clusters=6, n_init=20, random_state=42)`.
- **Silhouette Score:** `0.427646` (vs `0.427428` for `StandardScaler` at `K=6`).
- **Inertia:** `64.5408`.
- **Mean Stability ARI (5 seeds):** `0.996933`.
- **Comparison 2-Feature (`Income`, `Spending`, `StandardScaler`, `K=5`):** Silhouette `0.554657`, Inertia `65.5684`, Mean Stability ARI `1.000000`.
- **Discovered Segments (`K=6`):** `Mature Balanced Regulars` (45), `Young Mainstream Shoppers` (39), `High-Value Prime Shoppers` (39), `Affluent Conservative Savers` (32), `Value-Seeking High Spenders` (24), `Budget-Conscious Occasional Shoppers` (21).

## 21. Limitations

- Small, static 200-customer dataset (`Mall_Customers.csv`) without purchase frequency, recency, or transaction-level history.
- Unsupervised clustering does not establish ground-truth labels or predict future purchase intent.
- K-Means assigns every point to its nearest centroid and does not natively output calibrated probabilities.

## 22. Future Enhancements

- Incorporate behavioral RFM (Recency, Frequency, Monetary) features when transaction logs become available.
- Compare Gaussian Mixture Models (GMM) or HDBSCAN for non-spherical or density-based segments.
- Automate scheduled Prefect drift checks and MLflow retraining triggers when PSI exceeds `0.20`.
