# Deployment Guide

## 1. Local Development Execution (Windows PowerShell)

### Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

### Run End-to-End ML Pipeline

Option A — Run individual stages:

```powershell
python -m src.ingestion.ingestion
python -m src.validation.validate_data
python -m src.preprocessing.preprocess
python -m src.registry.model_registry
```

Option B — Run via Prefect orchestration:

```powershell
python -m orchestration.flows
```

Option C — Run via DVC pipeline:

```powershell
dvc repro
```

### Launch Services Locally

Terminal 1 — FastAPI Backend (`http://localhost:8000`):

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Terminal 2 — Streamlit Dashboard (`http://localhost:8501`):

```powershell
streamlit run dashboard/app.py --server.port 8501
```

Terminal 3 — Optional MLflow UI (`http://localhost:5000`):

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## 2. Docker Compose Deployment

### Build and Start Core Services (FastAPI + Streamlit)

```powershell
docker compose -f infrastructure/docker-compose.yml up --build
```

- FastAPI API & Swagger Docs: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

### Enable Optional MLflow UI Profile

```powershell
docker compose -f infrastructure/docker-compose.yml --profile mlflow up --build
```

### Enable Optional Prometheus & Grafana Monitoring Profile

```powershell
docker compose -f infrastructure/docker-compose.yml --profile monitoring up --build
```

- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (default credentials: `admin` / `admin`; import `monitoring/grafana/customer_intelligence_dashboard.json`)

### Stop Services

```powershell
docker compose -f infrastructure/docker-compose.yml --profile mlflow --profile monitoring down
```
