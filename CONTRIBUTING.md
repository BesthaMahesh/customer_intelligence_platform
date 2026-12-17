# Contributing to Customer Intelligence Platform

Thank you for contributing to the **Customer Intelligence & Segmentation Platform**.

## Development Setup

1. Clone the repository and create a Python 3.12 virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   ```
2. Verify code formatting and linting with Ruff:
   ```powershell
   ruff check src api dashboard orchestration tests
   ```
3. Run the automated test suite with Pytest:
   ```powershell
   pytest -v
   ```

## Engineering Standards

- Keep configuration in `params.yaml` and environment variables (`.env`), never hardcoded paths or magic numbers.
- Preserve `data/raw/Mall_Customers.csv` immutably; never modify raw data in place or silently drop observations.
- Ensure preprocessing pipelines (`StandardScaler` / `RobustScaler`) are saved alongside the model bundle so training and serving transformations remain identical.
- Never invent ground-truth labels or fabricate confidence probabilities for K-Means predictions.
- Add or update unit tests under `tests/` for any change to ingestion, validation, preprocessing, modeling, API routes, or monitoring.

## Pull Request Checklist

- [ ] `ruff check src api dashboard orchestration tests` passes with 0 errors.
- [ ] `pytest -v` passes all tests without skipped or relaxed assertions.
- [ ] Documentation (`README.md`, `MODEL_CARD.md`, `API_DOCUMENTATION.md`) reflects any behavioral or schema changes.
