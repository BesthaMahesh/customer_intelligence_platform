"""Reproducible Phase 1 data ingestion pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from src.utils.config import get_project_root, load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def _portable_path(path: Path) -> str:
    """Return a POSIX path relative to project root when possible for portability."""
    root = get_project_root()
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


@dataclass(frozen=True)
class IngestionResult:
    """Structured result returned by the data ingestion pipeline."""

    raw_path: str
    parquet_path: str
    metadata_path: str
    report_path: str
    row_count: int
    column_count: int
    raw_sha256: str
    ingested_at_utc: str


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file to verify raw data immutability."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize_columns(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Generate per-column schema, nullability, and summary statistics."""
    summaries: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        col_info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "non_null_count": int(series.notna().sum()),
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            col_info.update(
                {
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "mean": round(float(series.mean()), 4),
                    "std": round(float(series.std(ddof=1)), 4),
                    "median": float(series.median()),
                }
            )
        else:
            value_counts = series.value_counts(dropna=False).to_dict()
            col_info["value_counts"] = {str(k): int(v) for k, v in value_counts.items()}
        summaries[str(col)] = col_info
    return summaries


def run_ingestion(
    raw_path: str | Path | None = None,
    parquet_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    report_path: str | Path | None = None,
    params_path: str | Path | None = None,
) -> IngestionResult:
    """Execute Phase 1 ingestion: validate raw CSV, convert to Parquet, and emit reports."""
    params = load_params(params_path)
    data_cfg = params["data"]
    artifacts_cfg = params["artifacts"]

    resolved_raw = resolve_path(raw_path or data_cfg["raw_path"])
    resolved_parquet = resolve_path(parquet_path or data_cfg["processed_parquet_path"])
    resolved_metadata = resolve_path(metadata_path or data_cfg["metadata_path"])
    resolved_report = resolve_path(report_path or artifacts_cfg["ingestion_report_path"])

    logger.info("Starting data ingestion from %s", resolved_raw)

    if not resolved_raw.exists() or not resolved_raw.is_file():
        raise FileNotFoundError(f"Raw dataset file does not exist: {resolved_raw}")

    raw_sha256 = compute_file_sha256(resolved_raw)

    # Read with Pandas for ingestion and verify column contract
    df = pd.read_csv(resolved_raw)
    expected_columns: list[str] = list(data_cfg["expected_columns"])
    actual_columns = list(df.columns)

    missing_columns = [col for col in expected_columns if col not in actual_columns]
    unexpected_columns = [col for col in actual_columns if col not in expected_columns]

    if missing_columns:
        raise ValueError(
            f"Raw dataset is missing required columns: {missing_columns}. "
            f"Found columns: {actual_columns}"
        )
    if unexpected_columns:
        raise ValueError(
            f"Raw dataset contains unexpected columns: {unexpected_columns}. "
            f"Expected columns: {expected_columns}"
        )

    # Preserve exact column order without dropping or mutating any rows
    df = df[expected_columns]

    # Normalize string dtype cleanly for Parquet interoperability
    for cat_col in data_cfg.get("categorical_columns", []):
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype("string")

    if df.empty:
        raise ValueError(f"Raw dataset contains zero rows: {resolved_raw}")

    resolved_parquet.parent.mkdir(parents=True, exist_ok=True)
    resolved_metadata.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(resolved_parquet, engine="pyarrow", index=False)

    # Cross-verify Parquet readability and shape with Polars
    pl_df = pl.read_parquet(resolved_parquet)
    if pl_df.height != len(df) or pl_df.width != len(df.columns):
        raise RuntimeError(
            f"Parquet verification mismatch: pandas={(len(df), len(df.columns))}, "
            f"polars={(pl_df.height, pl_df.width)}"
        )

    ingested_at_utc = datetime.now(UTC).isoformat()
    column_summaries = _summarize_columns(df)
    duplicate_rows = int(df.duplicated().sum())
    id_col = data_cfg["id_column"]
    duplicate_ids = int(df[id_col].duplicated().sum()) if id_col in df.columns else 0

    metadata: dict[str, Any] = {
        "dataset_name": "Mall_Customers",
        "ingested_at_utc": ingested_at_utc,
        "raw_file": _portable_path(resolved_raw),
        "raw_file_size_bytes": resolved_raw.stat().st_size,
        "raw_sha256": raw_sha256,
        "processed_parquet_file": _portable_path(resolved_parquet),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": actual_columns,
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "polars_schema": {name: str(dtype) for name, dtype in pl_df.schema.items()},
    }

    ingestion_report: dict[str, Any] = {
        "status": "success",
        "ingested_at_utc": ingested_at_utc,
        "raw_sha256": raw_sha256,
        "expected_row_count": int(data_cfg.get("expected_row_count", len(df))),
        "actual_row_count": int(len(df)),
        "row_count_matches_expected": len(df) == int(data_cfg.get("expected_row_count", len(df))),
        "column_count": int(len(df.columns)),
        "duplicate_row_count": duplicate_rows,
        "duplicate_id_count": duplicate_ids,
        "total_missing_values": int(df.isna().sum().sum()),
        "columns": column_summaries,
    }

    with resolved_metadata.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    with resolved_report.open("w", encoding="utf-8") as handle:
        json.dump(ingestion_report, handle, indent=2)

    logger.info(
        "Ingestion complete: %d rows, %d columns written to %s",
        len(df),
        len(df.columns),
        resolved_parquet,
    )

    return IngestionResult(
        raw_path=str(resolved_raw),
        parquet_path=str(resolved_parquet),
        metadata_path=str(resolved_metadata),
        report_path=str(resolved_report),
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        raw_sha256=raw_sha256,
        ingested_at_utc=ingested_at_utc,
    )


def main() -> None:
    """CLI entrypoint for Phase 1 ingestion."""
    result = run_ingestion()
    logger.info("Ingestion summary: %s", json.dumps(asdict(result)))


if __name__ == "__main__":
    main()
