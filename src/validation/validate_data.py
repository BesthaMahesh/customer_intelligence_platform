"""Data quality validation suite with explicit schema, range, and outlier diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when one or more critical data quality expectations fail."""


@dataclass(frozen=True)
class ExpectationResult:
    """Result of a single explicit data quality expectation."""

    name: str
    column: str | None
    passed: bool
    observed_value: Any
    expected_condition: str
    severity: str = "critical"


@dataclass(frozen=True)
class ValidationSummary:
    """Overall validation outcome and generated artifact paths."""

    passed: bool
    validated_at_utc: str
    row_count: int
    column_count: int
    expectations_total: int
    expectations_passed: int
    expectations_failed: int
    validated_parquet_path: str
    reference_parquet_path: str
    report_path: str


def compute_outlier_diagnostics(df: pd.DataFrame, numeric_columns: list[str]) -> dict[str, Any]:
    """Inspect IQR and Z-score outliers without deleting valid observations."""
    diagnostics: dict[str, Any] = {}
    for col in numeric_columns:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        iqr_mask = (series < lower_fence) | (series > upper_fence)

        mean_val = float(series.mean())
        std_val = float(series.std(ddof=1))
        if std_val > 0:
            z_scores = (series - mean_val) / std_val
            z_mask = z_scores.abs() > 3.0
        else:
            z_mask = pd.Series(False, index=series.index)

        iqr_indices = df.index[iqr_mask].tolist()
        z_indices = df.index[z_mask].tolist()
        diagnostics[col] = {
            "count": int(series.count()),
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "min": float(series.min()),
            "q1": round(q1, 4),
            "median": float(series.median()),
            "q3": round(q3, 4),
            "max": float(series.max()),
            "iqr": round(iqr, 4),
            "iqr_lower_fence": round(lower_fence, 4),
            "iqr_upper_fence": round(upper_fence, 4),
            "iqr_outlier_count": int(iqr_mask.sum()),
            "iqr_outlier_values": [float(v) for v in series[iqr_mask].tolist()],
            "iqr_outlier_row_indices": [int(i) for i in iqr_indices],
            "zscore_gt_3_count": int(z_mask.sum()),
            "zscore_gt_3_row_indices": [int(i) for i in z_indices],
            "action_taken": "retained_for_inspection",
        }
    return diagnostics


def evaluate_expectations(
    df: pd.DataFrame,
    params: dict[str, Any],
) -> tuple[list[ExpectationResult], dict[str, Any]]:
    """Run all schema, missingness, uniqueness, range, and outlier checks."""
    data_cfg = params["data"]
    expected_columns: list[str] = list(data_cfg["expected_columns"])
    schema_cfg: dict[str, dict[str, Any]] = data_cfg["schema"]
    id_col: str = data_cfg["id_column"]

    expectations: list[ExpectationResult] = []

    # 1. Required columns
    missing_cols = [c for c in expected_columns if c not in df.columns]
    expectations.append(
        ExpectationResult(
            name="expect_table_columns_to_match_ordered_list",
            column=None,
            passed=len(missing_cols) == 0 and list(df.columns) == expected_columns,
            observed_value=list(df.columns),
            expected_condition=f"exact columns {expected_columns}",
        )
    )

    # 2. Non-empty dataset
    expectations.append(
        ExpectationResult(
            name="expect_table_row_count_to_be_positive",
            column=None,
            passed=len(df) > 0,
            observed_value=int(len(df)),
            expected_condition="row_count > 0",
        )
    )

    # 3. Duplicate full rows
    dup_rows = int(df.duplicated().sum())
    expectations.append(
        ExpectationResult(
            name="expect_no_duplicate_rows",
            column=None,
            passed=dup_rows == 0,
            observed_value=dup_rows,
            expected_condition="duplicate_rows == 0",
        )
    )

    # 4. Duplicate CustomerID
    if id_col in df.columns:
        dup_ids = int(df[id_col].duplicated().sum())
        expectations.append(
            ExpectationResult(
                name="expect_column_values_to_be_unique",
                column=id_col,
                passed=dup_ids == 0,
                observed_value=dup_ids,
                expected_condition="duplicate_ids == 0",
            )
        )

    # 5. Per-column type, nullability, range, and categorical set checks
    numeric_cols: list[str] = []
    for col, rules in schema_cfg.items():
        if col not in df.columns:
            continue

        series = df[col]
        null_count = int(series.isna().sum())
        if not rules.get("nullable", True):
            expectations.append(
                ExpectationResult(
                    name="expect_column_values_to_not_be_null",
                    column=col,
                    passed=null_count == 0,
                    observed_value=null_count,
                    expected_condition="null_count == 0",
                )
            )

        expected_dtype = rules.get("dtype", "")
        if expected_dtype.startswith("int") or expected_dtype.startswith("float"):
            is_num = bool(pd.api.types.is_numeric_dtype(series))
            expectations.append(
                ExpectationResult(
                    name="expect_column_to_be_numeric",
                    column=col,
                    passed=is_num,
                    observed_value=str(series.dtype),
                    expected_condition=f"numeric dtype ({expected_dtype})",
                )
            )
            if is_num:
                numeric_cols.append(col)
                min_bound = rules.get("min")
                max_bound = rules.get("max")
                non_null = series.dropna()
                if min_bound is not None and max_bound is not None and not non_null.empty:
                    out_of_range = int(((non_null < min_bound) | (non_null > max_bound)).sum())
                    expectations.append(
                        ExpectationResult(
                            name="expect_column_values_to_be_between",
                            column=col,
                            passed=out_of_range == 0,
                            observed_value={
                                "min": float(non_null.min()),
                                "max": float(non_null.max()),
                                "out_of_range_count": out_of_range,
                            },
                            expected_condition=f"{min_bound} <= value <= {max_bound}",
                        )
                    )
        elif expected_dtype == "string":
            is_str = bool(
                pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)
            )
            expectations.append(
                ExpectationResult(
                    name="expect_column_to_be_string",
                    column=col,
                    passed=is_str,
                    observed_value=str(series.dtype),
                    expected_condition="string dtype",
                )
            )
            allowed_values = rules.get("allowed_values")
            if allowed_values:
                invalid_vals = sorted(
                    set(series.dropna().astype(str).unique()) - set(allowed_values)
                )
                expectations.append(
                    ExpectationResult(
                        name="expect_column_values_to_be_in_set",
                        column=col,
                        passed=len(invalid_vals) == 0,
                        observed_value={
                            "unique_values": sorted(series.dropna().astype(str).unique().tolist()),
                            "unexpected_values": invalid_vals,
                        },
                        expected_condition=f"values in {allowed_values}",
                    )
                )

    outlier_diagnostics = compute_outlier_diagnostics(df, numeric_cols)
    return expectations, outlier_diagnostics


def run_validation(
    input_parquet_path: str | Path | None = None,
    validated_parquet_path: str | Path | None = None,
    reference_parquet_path: str | Path | None = None,
    report_path: str | Path | None = None,
    params_path: str | Path | None = None,
) -> ValidationSummary:
    """Validate ingested customer dataset, generate quality report, and write validated outputs."""
    params = load_params(params_path)
    data_cfg = params["data"]
    artifacts_cfg = params["artifacts"]

    resolved_input = resolve_path(input_parquet_path or data_cfg["processed_parquet_path"])
    resolved_validated = resolve_path(validated_parquet_path or data_cfg["validated_parquet_path"])
    resolved_reference = resolve_path(reference_parquet_path or data_cfg["reference_path"])
    resolved_report = resolve_path(report_path or artifacts_cfg["quality_report_path"])

    logger.info("Running data validation on %s", resolved_input)
    if not resolved_input.exists():
        raise FileNotFoundError(f"Processed parquet file not found: {resolved_input}")

    df = pd.read_parquet(resolved_input)
    expectations, outlier_diagnostics = evaluate_expectations(df, params)

    passed_count = sum(1 for exp in expectations if exp.passed)
    failed_expectations = [exp for exp in expectations if not exp.passed]
    overall_passed = len(failed_expectations) == 0
    validated_at_utc = datetime.now(UTC).isoformat()

    report_payload: dict[str, Any] = {
        "status": "passed" if overall_passed else "failed",
        "validated_at_utc": validated_at_utc,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "expectations_total": len(expectations),
        "expectations_passed": passed_count,
        "expectations_failed": len(failed_expectations),
        "expectations": [asdict(exp) for exp in expectations],
        "outlier_diagnostics": outlier_diagnostics,
        "statistical_summary": json.loads(
            df.describe(include="all").replace({np.nan: None}).to_json()
        ),
    }

    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    with resolved_report.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    if not overall_passed:
        failed_names = [f"{exp.name}({exp.column})" for exp in failed_expectations]
        logger.error("Data validation failed: %s", failed_names)
        raise DataValidationError(
            f"Data validation failed on {len(failed_expectations)} expectation(s): {failed_names}"
        )

    # Write validated and reference datasets without silently removing any records
    resolved_validated.parent.mkdir(parents=True, exist_ok=True)
    resolved_reference.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(resolved_validated, engine="pyarrow", index=False)
    df.to_parquet(resolved_reference, engine="pyarrow", index=False)

    logger.info(
        "Data validation passed (%d/%d checks). Validated dataset saved to %s",
        passed_count,
        len(expectations),
        resolved_validated,
    )

    return ValidationSummary(
        passed=overall_passed,
        validated_at_utc=validated_at_utc,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        expectations_total=len(expectations),
        expectations_passed=passed_count,
        expectations_failed=len(failed_expectations),
        validated_parquet_path=str(resolved_validated),
        reference_parquet_path=str(resolved_reference),
        report_path=str(resolved_report),
    )


def main() -> None:
    """CLI entrypoint for Phase 2 data validation."""
    summary = run_validation()
    logger.info("Validation summary: %s", json.dumps(asdict(summary)))


if __name__ == "__main__":
    main()
