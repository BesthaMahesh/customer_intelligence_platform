"""Automated tests for Phase 1 data ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.ingestion import compute_file_sha256, run_ingestion


def test_ingestion_real_dataset(tmp_path: Path) -> None:
    """Verify full ingestion of the 200-record Mall_Customers.csv dataset."""
    parquet_out = tmp_path / "customers.parquet"
    metadata_out = tmp_path / "metadata.json"
    report_out = tmp_path / "data_ingestion_report.json"

    result = run_ingestion(
        parquet_path=parquet_out,
        metadata_path=metadata_out,
        report_path=report_out,
    )

    assert result.row_count == 200
    assert result.column_count == 5
    assert parquet_out.exists()
    assert metadata_out.exists()
    assert report_out.exists()

    df = pd.read_parquet(parquet_out)
    assert len(df) == 200
    assert list(df.columns) == [
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
    ]

    metadata = json.loads(metadata_out.read_text(encoding="utf-8"))
    assert metadata["row_count"] == 200
    assert metadata["column_count"] == 5
    assert metadata["raw_sha256"] == result.raw_sha256

    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert report["actual_row_count"] == 200
    assert report["row_count_matches_expected"] is True
    assert report["total_missing_values"] == 0
    assert report["duplicate_row_count"] == 0
    assert report["duplicate_id_count"] == 0


def test_ingestion_missing_raw_file(tmp_path: Path) -> None:
    """Raise FileNotFoundError when the raw CSV does not exist."""
    missing_csv = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        run_ingestion(
            raw_path=missing_csv,
            parquet_path=tmp_path / "out.parquet",
            metadata_path=tmp_path / "meta.json",
            report_path=tmp_path / "report.json",
        )


def test_ingestion_missing_required_column(tmp_path: Path) -> None:
    """Raise ValueError when required columns are missing from raw CSV."""
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame(
        {
            "CustomerID": [1, 2],
            "Gender": ["Male", "Female"],
            "Age": [25, 30],
            "Annual Income (k$)": [40, 50],
        }
    ).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        run_ingestion(
            raw_path=bad_csv,
            parquet_path=tmp_path / "out.parquet",
            metadata_path=tmp_path / "meta.json",
            report_path=tmp_path / "report.json",
        )


def test_raw_csv_unchanged_after_ingestion(tmp_path: Path) -> None:
    """Ensure raw CSV bytes are never modified by ingestion."""
    raw_csv = Path("data/raw/Mall_Customers.csv")
    before_hash = compute_file_sha256(raw_csv)

    run_ingestion(
        parquet_path=tmp_path / "customers.parquet",
        metadata_path=tmp_path / "metadata.json",
        report_path=tmp_path / "report.json",
    )

    after_hash = compute_file_sha256(raw_csv)
    assert before_hash == after_hash
