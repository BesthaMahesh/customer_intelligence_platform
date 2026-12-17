"""Automated tests for Phase 6 Evidently + statistical drift monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.drift_monitor import compute_psi, run_drift_monitoring


def test_psi_identical_vs_shifted_distributions() -> None:
    """Verify PSI is ~0 for identical distributions and high for shifted distributions."""
    rng = np.random.default_rng(42)
    ref = pd.Series(rng.normal(loc=40, scale=10, size=200))
    shifted = pd.Series(rng.normal(loc=70, scale=10, size=200))

    assert compute_psi(ref, ref) < 0.01
    assert compute_psi(ref, shifted) > 0.50


def test_drift_monitoring_no_drift_on_reference(tmp_path: Path) -> None:
    """Running drift monitor against reference data itself reports no drift."""
    ref_df = pd.read_parquet("data/reference/reference_customers.parquet")
    json_out = tmp_path / "drift.json"
    html_out = tmp_path / "drift.html"

    res = run_drift_monitoring(
        reference_df=ref_df,
        current_df=ref_df.copy(),
        json_report_path=json_out,
        html_report_path=html_out,
    )

    assert res.dataset_drift_detected is False
    assert res.drifted_features == []
    assert json_out.exists()
    assert html_out.exists()


def test_drift_monitoring_detects_simulated_shift(tmp_path: Path) -> None:
    """Running drift monitor on shifted Age & Income triggers feature drift detection."""
    ref_df = pd.read_parquet("data/reference/reference_customers.parquet")
    shifted_df = ref_df.copy()
    shifted_df["Age"] = shifted_df["Age"] + 25
    shifted_df["Annual Income (k$)"] = shifted_df["Annual Income (k$)"] + 50

    json_out = tmp_path / "drift_shifted.json"
    html_out = tmp_path / "drift_shifted.html"

    res = run_drift_monitoring(
        reference_df=ref_df,
        current_df=shifted_df,
        json_report_path=json_out,
        html_report_path=html_out,
    )

    assert res.dataset_drift_detected is True
    assert "Age" in res.drifted_features
    assert "Annual Income (k$)" in res.drifted_features

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["segment_distribution_drift"]["available"] is True
