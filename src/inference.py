"""Lightweight inference utilities decoupled from training and plotting dependencies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def predict_from_bundle(
    bundle: dict[str, Any],
    records: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Run consistent preprocessing + KMeans inference using a loaded bundle."""
    feature_cols: list[str] = list(bundle["feature_columns"])
    missing = [col for col in feature_cols if col not in records.columns]
    if missing:
        raise ValueError(f"Prediction input missing required features: {missing}")

    ordered = records[feature_cols].astype(float)
    X_scaled = bundle["preprocessor"].transform(ordered)
    cluster_ids = bundle["model"].predict(np.asarray(X_scaled, dtype=float))

    profiles = bundle["segment_profiles"]
    model_version = str(bundle.get("model_version", "1.0.0"))
    results: list[dict[str, Any]] = []
    for cid in cluster_ids:
        cid_int = int(cid)
        profile = profiles.get(cid_int) or profiles.get(str(cid_int)) or {}
        results.append(
            {
                "customer_segment": cid_int,
                "segment_name": str(profile.get("segment_name", f"Cluster {cid_int}")),
                "marketing_strategy": str(profile.get("marketing_strategy", "")),
                "confidence_note": "K-Means does not provide calibrated class probabilities.",
                "model_version": model_version,
            }
        )
    return results
