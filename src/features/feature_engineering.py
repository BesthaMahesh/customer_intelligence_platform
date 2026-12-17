"""Feature selection and engineering for customer segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class FeatureSet:
    """Container holding selected feature matrix and retained identifier/demographic columns."""

    feature_columns: list[str]
    features_df: pd.DataFrame
    demographics_df: pd.DataFrame
    full_df: pd.DataFrame


def get_feature_columns(
    feature_set_name: str = "primary",
    params_path: str | Path | None = None,
) -> list[str]:
    """Return ordered model feature columns from params.yaml."""
    params = load_params(params_path)
    features_cfg = params["features"]
    id_col = params["data"]["id_column"]

    if feature_set_name == "primary":
        cols = list(features_cfg["primary_features"])
    elif feature_set_name == "comparison":
        cols = list(features_cfg["comparison_features"])
    else:
        raise ValueError(
            f"Unknown feature_set_name '{feature_set_name}'. Use 'primary' or 'comparison'."
        )

    if id_col in cols:
        raise ValueError(f"Identifier column '{id_col}' must never be included as a model feature.")
    if "Gender" in cols:
        raise ValueError("Demographic column 'Gender' must be excluded from numerical K-Means.")
    return cols


def assign_age_group(age_series: pd.Series) -> pd.Series:
    """Create readable age bands for demographic reporting (not used in K-Means training)."""
    bins = [17, 25, 35, 45, 55, 120]
    labels = ["18-25", "26-35", "36-45", "46-55", "56+"]
    return pd.cut(age_series, bins=bins, labels=labels, right=True).astype("string")


def build_feature_dataset(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    params_path: str | Path | None = None,
) -> FeatureSet:
    """Extract ordered numerical features alongside retained ID and demographic columns."""
    params = load_params(params_path)
    data_cfg = params["data"]
    id_col: str = data_cfg["id_column"]
    demographic_cols: list[str] = list(params["features"]["demographic_columns"])

    selected_cols = feature_columns or get_feature_columns("primary", params_path=params_path)
    if id_col in selected_cols:
        raise ValueError(f"Identifier column '{id_col}' cannot be used as a model feature.")

    missing = [col for col in selected_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Input dataframe missing requested feature columns: {missing}")

    features_df = df[selected_cols].astype(float).copy()
    retained_cols = [c for c in [id_col, *demographic_cols] if c in df.columns]
    demographics_df = df[retained_cols].copy()
    if "Age" in df.columns:
        demographics_df["AgeGroup"] = assign_age_group(df["Age"])

    full_df = pd.concat([demographics_df, features_df], axis=1)
    return FeatureSet(
        feature_columns=list(selected_cols),
        features_df=features_df,
        demographics_df=demographics_df,
        full_df=full_df,
    )


def run_feature_engineering(
    validated_parquet_path: str | Path | None = None,
    output_features_path: str | Path | None = None,
    feature_set_name: str = "primary",
    params_path: str | Path | None = None,
) -> Path:
    """Load validated customer data, engineer feature dataset, and persist to Parquet."""
    params = load_params(params_path)
    data_cfg = params["data"]

    resolved_input = resolve_path(validated_parquet_path or data_cfg["validated_parquet_path"])
    resolved_output = resolve_path(output_features_path or data_cfg["features_path"])

    if not resolved_input.exists():
        raise FileNotFoundError(f"Validated dataset not found: {resolved_input}")

    df = pd.read_parquet(resolved_input)
    feature_cols = get_feature_columns(feature_set_name=feature_set_name, params_path=params_path)
    feature_set = build_feature_dataset(df, feature_columns=feature_cols, params_path=params_path)

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    feature_set.full_df.to_parquet(resolved_output, engine="pyarrow", index=False)

    logger.info(
        "Engineered feature dataset (%d rows, features=%s) written to %s",
        len(feature_set.full_df),
        feature_set.feature_columns,
        resolved_output,
    )
    return resolved_output


def main() -> None:
    """CLI entrypoint for feature engineering."""
    run_feature_engineering()


if __name__ == "__main__":
    main()
