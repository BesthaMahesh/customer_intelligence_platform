"""Automated tests for Phase 3 K-Means training, evaluation, and Phase 4 MLflow registry."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.evaluation.evaluate import generate_cluster_profiles
from src.inference import predict_from_bundle
from src.ingestion.ingestion import run_ingestion
from src.training.train import run_training
from src.validation.validate_data import run_validation


def test_training_and_artifacts_end_to_end(tmp_path: Path) -> None:
    """Run full ingestion -> validation -> training on the real 200-record dataset."""
    ingested = tmp_path / "customers.parquet"
    validated = tmp_path / "customers_validated.parquet"
    reference = tmp_path / "reference.parquet"

    run_ingestion(
        parquet_path=ingested,
        metadata_path=tmp_path / "meta.json",
        report_path=tmp_path / "ingest.json",
    )
    run_validation(
        input_parquet_path=ingested,
        validated_parquet_path=validated,
        reference_parquet_path=reference,
        report_path=tmp_path / "quality.json",
    )

    result, evaluations, eval_payload = run_training(validated_parquet_path=validated)

    assert result.selected_k >= 2
    assert result.silhouette_score >= 0.30
    assert result.meets_selection_criteria is True
    assert len(evaluations) == 36  # 2 feature sets * 2 scalers * 9 K values (2..10)
    assert Path(result.bundle_path).exists()
    assert Path(result.metadata_path).exists()
    assert Path(result.evaluation_report_path).exists()
    assert Path(result.cluster_profiles_path).exists()
    assert Path(result.segments_csv_path).exists()
    assert len(result.plot_paths) == 8

    # Verify segments CSV preserves all 200 records
    seg_df = pd.read_csv(result.segments_csv_path)
    assert len(seg_df) == 200
    assert {"Cluster", "SegmentName"}.issubset(seg_df.columns)

    # Verify saved bundle loads and predicts consistently
    bundle = joblib.load(result.bundle_path)
    sample = pd.DataFrame(
        [
            {
                "Age": 25,
                "Annual Income (k$)": 40,
                "Spending Score (1-100)": 75,
            }
        ]
    )
    preds = predict_from_bundle(bundle, sample)
    assert len(preds) == 1
    assert 0 <= preds[0]["customer_segment"] < result.selected_k
    assert "K-Means does not provide calibrated class probabilities" in preds[0]["confidence_note"]


def test_cluster_profiles_are_data_driven() -> None:
    """Verify cluster profile names are assigned dynamically from actual centroids."""
    df = pd.DataFrame(
        {
            "CustomerID": [1, 2, 3, 4],
            "Gender": ["Female", "Male", "Female", "Male"],
            "Age": [28, 30, 52, 55],
            "Annual Income (k$)": [110, 115, 22, 24],
            "Spending Score (1-100)": [90, 88, 12, 15],
            "Cluster": [0, 0, 1, 1],
        }
    )
    profiles = generate_cluster_profiles(df)
    assert len(profiles) == 2
    assert profiles.loc[profiles["cluster_id"] == 0, "segment_name"].iloc[0] == (
        "High-Value Prime Shoppers"
    )
    assert profiles.loc[profiles["cluster_id"] == 1, "segment_name"].iloc[0] == (
        "Budget-Conscious Occasional Shoppers"
    )

    # Verify swapping cluster IDs swaps the assigned names correspondingly (no hardcoded IDs)
    df_swapped = df.copy()
    df_swapped["Cluster"] = df_swapped["Cluster"].map({0: 1, 1: 0})
    profiles_swapped = generate_cluster_profiles(df_swapped)
    assert profiles_swapped.loc[profiles_swapped["cluster_id"] == 1, "segment_name"].iloc[0] == (
        "High-Value Prime Shoppers"
    )


def test_model_evaluation_json_has_comparisons() -> None:
    """Verify evaluation JSON contains 2-feature vs 3-feature and scaler comparisons."""
    eval_path = Path("artifacts/reports/model_evaluation.json")
    if not eval_path.exists():
        run_training()
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    assert "feature_set_comparison" in payload["comparisons"]
    assert "primary" in payload["comparisons"]["feature_set_comparison"]
    assert "comparison" in payload["comparisons"]["feature_set_comparison"]
    assert "primary_scaler_comparison" in payload["comparisons"]
