"""Reproducible preprocessing pipelines and scaler comparison utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.features.feature_engineering import build_feature_dataset, get_feature_columns
from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

SCALER_REGISTRY = {
    "standard": StandardScaler,
    "robust": RobustScaler,
}


@dataclass(frozen=True)
class PreprocessingResult:
    """Summary returned after running the preprocessing pipeline."""

    scaling_method: str
    feature_columns: list[str]
    row_count: int
    preprocessor_path: str
    comparison_report_path: str
    processed_at_utc: str


def build_preprocessor(
    feature_columns: list[str],
    scaling_method: str = "standard",
) -> Pipeline:
    """Construct a Scikit-learn Pipeline scaling only the ordered numerical features."""
    method = scaling_method.lower().strip()
    if method not in SCALER_REGISTRY:
        raise ValueError(
            f"Unsupported scaling_method '{scaling_method}'. "
            f"Choose from: {sorted(SCALER_REGISTRY.keys())}"
        )

    if "CustomerID" in feature_columns:
        raise ValueError("CustomerID must never be passed to the preprocessing scaler.")

    scaler = SCALER_REGISTRY[method]()
    transformer = ColumnTransformer(
        transformers=[("numeric_scaler", scaler, list(feature_columns))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("preprocessor", transformer)])


def fit_preprocessor(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    scaling_method: str = "standard",
) -> tuple[Pipeline, np.ndarray]:
    """Fit preprocessor strictly on training data and return pipeline + transformed array."""
    pipeline = build_preprocessor(feature_columns=feature_columns, scaling_method=scaling_method)
    ordered_df = train_df[list(feature_columns)].astype(float)
    transformed = pipeline.fit_transform(ordered_df)
    return pipeline, np.asarray(transformed, dtype=float)


def transform_features(
    pipeline: Pipeline,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    """Transform features using a previously fitted preprocessing pipeline."""
    ordered_df = df[list(feature_columns)].astype(float)
    transformed = pipeline.transform(ordered_df)
    return np.asarray(transformed, dtype=float)


def save_preprocessor(
    pipeline: Pipeline,
    feature_columns: list[str],
    scaling_method: str,
    output_path: str | Path,
) -> Path:
    """Persist fitted preprocessor together with its feature contract metadata."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline,
        "feature_columns": list(feature_columns),
        "scaling_method": scaling_method,
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    joblib.dump(payload, target)
    return target


def load_preprocessor(input_path: str | Path) -> dict[str, Any]:
    """Load persisted preprocessor payload and verify required keys."""
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Preprocessor artifact not found: {target}")
    payload = joblib.load(target)
    for key in ("pipeline", "feature_columns", "scaling_method"):
        if key not in payload:
            raise ValueError(f"Invalid preprocessor artifact missing key '{key}': {target}")
    return payload


def compare_scalers(
    df: pd.DataFrame,
    feature_columns: list[str],
    methods: list[str] | None = None,
) -> dict[str, Any]:
    """Fit and summarize StandardScaler vs RobustScaler statistics without data mutation."""
    scaler_methods = methods or ["standard", "robust"]
    comparison: dict[str, Any] = {
        "feature_columns": list(feature_columns),
        "row_count": int(len(df)),
        "scalers": {},
    }

    for method in scaler_methods:
        _, scaled = fit_preprocessor(df, feature_columns=feature_columns, scaling_method=method)
        scaled_df = pd.DataFrame(scaled, columns=feature_columns)
        feature_stats: dict[str, dict[str, float]] = {}
        for col in feature_columns:
            series = scaled_df[col]
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            feature_stats[col] = {
                "mean": round(float(series.mean()), 6),
                "std": round(float(series.std(ddof=1)), 6),
                "median": round(float(series.median()), 6),
                "iqr": round(q3 - q1, 6),
                "min": round(float(series.min()), 6),
                "max": round(float(series.max()), 6),
            }
        comparison["scalers"][method] = feature_stats

    return comparison


def run_preprocessing(
    validated_parquet_path: str | Path | None = None,
    preprocessor_path: str | Path | None = None,
    comparison_report_path: str | Path | None = None,
    scaling_method: str | None = None,
    feature_set_name: str = "primary",
    params_path: str | Path | None = None,
) -> PreprocessingResult:
    """Run Phase 2 feature selection, scaler comparison, and preprocessor persistence."""
    params = load_params(params_path)
    data_cfg = params["data"]
    features_cfg = params["features"]
    artifacts_cfg = params["artifacts"]

    resolved_input = resolve_path(validated_parquet_path or data_cfg["validated_parquet_path"])
    resolved_preprocessor = resolve_path(preprocessor_path or artifacts_cfg["preprocessor_path"])
    resolved_comparison = resolve_path(
        comparison_report_path or (Path(artifacts_cfg["reports_dir"]) / "scaling_comparison.json")
    )
    selected_method = scaling_method or features_cfg["default_scaling"]

    if not resolved_input.exists():
        raise FileNotFoundError(f"Validated dataset not found: {resolved_input}")

    df = pd.read_parquet(resolved_input)
    feature_cols = get_feature_columns(feature_set_name=feature_set_name, params_path=params_path)
    feature_set = build_feature_dataset(df, feature_columns=feature_cols, params_path=params_path)

    # Save engineered feature dataset as part of Phase 2 outputs
    features_output = resolve_path(data_cfg["features_path"])
    features_output.parent.mkdir(parents=True, exist_ok=True)
    feature_set.full_df.to_parquet(features_output, engine="pyarrow", index=False)

    # Fit selected preprocessor and save artifact
    pipeline, _ = fit_preprocessor(
        feature_set.features_df,
        feature_columns=feature_cols,
        scaling_method=selected_method,
    )
    save_preprocessor(
        pipeline=pipeline,
        feature_columns=feature_cols,
        scaling_method=selected_method,
        output_path=resolved_preprocessor,
    )

    # Compare StandardScaler vs RobustScaler
    comparison = compare_scalers(
        feature_set.features_df,
        feature_columns=feature_cols,
        methods=list(features_cfg["scaling_methods"]),
    )
    processed_at_utc = datetime.now(UTC).isoformat()
    comparison["generated_at_utc"] = processed_at_utc
    comparison["selected_default_scaling"] = selected_method

    resolved_comparison.parent.mkdir(parents=True, exist_ok=True)
    with resolved_comparison.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2)

    logger.info(
        "Preprocessing complete (method=%s, features=%s). Saved artifact to %s",
        selected_method,
        feature_cols,
        resolved_preprocessor,
    )

    return PreprocessingResult(
        scaling_method=selected_method,
        feature_columns=feature_cols,
        row_count=int(len(feature_set.features_df)),
        preprocessor_path=str(resolved_preprocessor),
        comparison_report_path=str(resolved_comparison),
        processed_at_utc=processed_at_utc,
    )


def main() -> None:
    """CLI entrypoint for Phase 2 preprocessing."""
    result = run_preprocessing()
    logger.info("Preprocessing summary: %s", json.dumps(asdict(result)))


if __name__ == "__main__":
    main()
