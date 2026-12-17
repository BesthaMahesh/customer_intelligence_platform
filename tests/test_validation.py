"""Automated tests for Phase 2 data quality and validation suite."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.ingestion import run_ingestion
from src.validation.validate_data import DataValidationError, run_validation


def test_validation_real_dataset(tmp_path: Path) -> None:
    """Validate the ingested 200-record dataset passes all quality expectations."""
    ingested_parquet = tmp_path / "customers.parquet"
    run_ingestion(
        parquet_path=ingested_parquet,
        metadata_path=tmp_path / "metadata.json",
        report_path=tmp_path / "ingestion_report.json",
    )

    validated_parquet = tmp_path / "customers_validated.parquet"
    reference_parquet = tmp_path / "reference_customers.parquet"
    quality_report = tmp_path / "data_quality_report.json"

    summary = run_validation(
        input_parquet_path=ingested_parquet,
        validated_parquet_path=validated_parquet,
        reference_parquet_path=reference_parquet,
        report_path=quality_report,
    )

    assert summary.passed is True
    assert summary.row_count == 200
    assert summary.expectations_failed == 0
    assert validated_parquet.exists()
    assert reference_parquet.exists()
    assert quality_report.exists()

    report = json.loads(quality_report.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert "outlier_diagnostics" in report
    assert set(report["outlier_diagnostics"].keys()) == {
        "CustomerID",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
    }
    # Ensure no observations were silently removed
    assert len(pd.read_parquet(validated_parquet)) == 200


def test_validation_rejects_missing_values(tmp_path: Path) -> None:
    """Ensure missing values trigger DataValidationError."""
    bad_parquet = tmp_path / "missing.parquet"
    pd.DataFrame(
        {
            "CustomerID": [1, 2],
            "Gender": ["Male", "Female"],
            "Age": [25.0, None],
            "Annual Income (k$)": [40, 50],
            "Spending Score (1-100)": [60, 70],
        }
    ).to_parquet(bad_parquet, index=False)

    with pytest.raises(DataValidationError, match="Data validation failed"):
        run_validation(
            input_parquet_path=bad_parquet,
            validated_parquet_path=tmp_path / "validated.parquet",
            reference_parquet_path=tmp_path / "ref.parquet",
            report_path=tmp_path / "report.json",
        )


def test_validation_rejects_duplicate_ids_and_rows(tmp_path: Path) -> None:
    """Ensure duplicate CustomerID or full rows fail validation."""
    dup_parquet = tmp_path / "duplicates.parquet"
    pd.DataFrame(
        {
            "CustomerID": [1, 1],
            "Gender": ["Male", "Male"],
            "Age": [25, 25],
            "Annual Income (k$)": [40, 40],
            "Spending Score (1-100)": [60, 60],
        }
    ).to_parquet(dup_parquet, index=False)

    with pytest.raises(DataValidationError):
        run_validation(
            input_parquet_path=dup_parquet,
            validated_parquet_path=tmp_path / "validated.parquet",
            reference_parquet_path=tmp_path / "ref.parquet",
            report_path=tmp_path / "report.json",
        )


def test_validation_rejects_out_of_range_values(tmp_path: Path) -> None:
    """Ensure out-of-range numerical values fail validation."""
    out_of_range = tmp_path / "range_error.parquet"
    pd.DataFrame(
        {
            "CustomerID": [1, 2],
            "Gender": ["Male", "Female"],
            "Age": [25, 15],  # below min 18
            "Annual Income (k$)": [40, 50],
            "Spending Score (1-100)": [60, 105],  # above max 100
        }
    ).to_parquet(out_of_range, index=False)

    with pytest.raises(DataValidationError):
        run_validation(
            input_parquet_path=out_of_range,
            validated_parquet_path=tmp_path / "validated.parquet",
            reference_parquet_path=tmp_path / "ref.parquet",
            report_path=tmp_path / "report.json",
        )
