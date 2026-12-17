"""Automated tests for Phase 2 feature engineering and preprocessing pipelines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import build_feature_dataset, get_feature_columns
from src.preprocessing.preprocess import (
    build_preprocessor,
    compare_scalers,
    fit_preprocessor,
    load_preprocessor,
    save_preprocessor,
    transform_features,
)


def _sample_customer_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CustomerID": [1, 2, 3, 4, 5],
            "Gender": ["Male", "Female", "Female", "Male", "Female"],
            "Age": [19, 35, 50, 23, 40],
            "Annual Income (k$)": [15, 60, 120, 30, 80],
            "Spending Score (1-100)": [39, 55, 15, 85, 70],
        }
    )


def test_feature_selection_excludes_id_and_gender() -> None:
    """Primary and comparison feature lists must exclude CustomerID and Gender."""
    primary = get_feature_columns("primary")
    comparison = get_feature_columns("comparison")

    assert primary == ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    assert comparison == ["Annual Income (k$)", "Spending Score (1-100)"]
    assert "CustomerID" not in primary
    assert "Gender" not in primary


def test_build_feature_dataset_preserves_demographics_separately() -> None:
    """Verify features_df contains only numerical model features while demographics are retained."""
    df = _sample_customer_df()
    feature_set = build_feature_dataset(df)

    assert list(feature_set.features_df.columns) == [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
    ]
    assert "CustomerID" in feature_set.demographics_df.columns
    assert "Gender" in feature_set.demographics_df.columns
    assert "AgeGroup" in feature_set.demographics_df.columns


def test_preprocessor_rejects_customer_id() -> None:
    """Passing CustomerID into build_preprocessor must raise ValueError."""
    with pytest.raises(ValueError, match="CustomerID"):
        build_preprocessor(["CustomerID", "Age"], scaling_method="standard")


def test_fit_save_load_transform_consistency(tmp_path: Path) -> None:
    """Verify saved preprocessor reproduces identical transformations on reload."""
    df = _sample_customer_df()
    cols = get_feature_columns("primary")

    pipeline, scaled_train = fit_preprocessor(df, cols, scaling_method="standard")
    artifact_path = save_preprocessor(pipeline, cols, "standard", tmp_path / "prep.joblib")
    loaded = load_preprocessor(artifact_path)

    reloaded_scaled = transform_features(loaded["pipeline"], df, loaded["feature_columns"])
    np.testing.assert_allclose(scaled_train, reloaded_scaled, atol=1e-12)
    # StandardScaler mean ~ 0
    np.testing.assert_allclose(scaled_train.mean(axis=0), np.zeros(len(cols)), atol=1e-12)


def test_compare_scalers_returns_both_methods() -> None:
    """Compare StandardScaler and RobustScaler outputs cleanly."""
    df = _sample_customer_df()
    cols = get_feature_columns("primary")
    report = compare_scalers(df, cols)

    assert set(report["scalers"].keys()) == {"standard", "robust"}
    for col in cols:
        assert abs(report["scalers"]["robust"][col]["median"]) < 1e-9
    # Verify JSON-serializable
    assert json.dumps(report)
