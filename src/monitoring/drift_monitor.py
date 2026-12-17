"""Evidently + statistical feature, missingness, and segment drift monitoring."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp

from src.training.train import predict_from_bundle
from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DriftMonitoringResult:
    """Structured result returned after running drift monitoring."""

    generated_at_utc: str
    reference_row_count: int
    current_row_count: int
    dataset_drift_detected: bool
    drifted_features: list[str]
    json_report_path: str
    html_report_path: str


def compute_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current distributions."""
    ref_vals = reference.dropna().to_numpy(dtype=float)
    cur_vals = current.dropna().to_numpy(dtype=float)
    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_vals), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_vals), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


def _compute_segment_distribution_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    bundle_path: Path,
) -> dict[str, Any]:
    """Compare predicted segment share shifts between reference and current batches."""
    if not bundle_path.exists():
        return {"available": False, "reason": "model_bundle_not_found"}

    bundle = joblib.load(bundle_path)
    feature_cols: list[str] = list(bundle["feature_columns"])
    if not all(col in reference_df.columns and col in current_df.columns for col in feature_cols):
        return {"available": False, "reason": "missing_feature_columns"}

    ref_clean = reference_df[feature_cols].dropna()
    cur_clean = current_df[feature_cols].dropna()
    if ref_clean.empty or cur_clean.empty:
        return {"available": False, "reason": "empty_non_null_rows"}

    ref_preds = pd.DataFrame(predict_from_bundle(bundle, ref_clean))
    cur_preds = pd.DataFrame(predict_from_bundle(bundle, cur_clean))

    ref_shares = ref_preds["customer_segment"].value_counts(normalize=True).to_dict()
    cur_shares = cur_preds["customer_segment"].value_counts(normalize=True).to_dict()

    all_segments = sorted(set(ref_shares.keys()) | set(cur_shares.keys()))
    comparison: dict[str, Any] = {}
    max_abs_shift = 0.0
    for seg in all_segments:
        ref_s = float(ref_shares.get(seg, 0.0))
        cur_s = float(cur_shares.get(seg, 0.0))
        shift = round(abs(cur_s - ref_s), 4)
        max_abs_shift = max(max_abs_shift, shift)
        comparison[str(seg)] = {
            "reference_share": round(ref_s, 4),
            "current_share": round(cur_s, 4),
            "abs_share_shift": shift,
        }

    return {
        "available": True,
        "max_abs_share_shift": round(max_abs_shift, 4),
        "segments": comparison,
    }


def run_drift_monitoring(
    reference_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    drift_config_path: str | Path | None = None,
    json_report_path: str | Path | None = None,
    html_report_path: str | Path | None = None,
    params_path: str | Path | None = None,
) -> DriftMonitoringResult:
    """Run Evidently + statistical drift analysis and emit JSON + HTML reports."""
    params = load_params(params_path)
    mon_cfg_path = resolve_path(drift_config_path or params["monitoring"]["drift_config_path"])
    with mon_cfg_path.open("r", encoding="utf-8") as handle:
        drift_cfg = yaml.safe_load(handle)["monitoring"]

    ref_path = resolve_path(drift_cfg["reference_dataset_path"])
    if reference_df is None:
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference dataset not found: {ref_path}")
        reference_df = pd.read_parquet(ref_path)

    if current_df is None:
        # When called standalone without an incoming batch, evaluate validated dataset vs reference
        current_df = pd.read_parquet(resolve_path(params["data"]["validated_parquet_path"]))

    monitored_features: list[str] = list(drift_cfg["monitored_features"])
    categorical_features: list[str] = list(drift_cfg.get("categorical_features", []))
    tests_cfg = drift_cfg["tests"]
    p_threshold = float(tests_cfg["ks_p_value_threshold"])
    psi_critical = float(tests_cfg["psi_critical_threshold"])
    max_missing_share = float(tests_cfg["max_missing_share"])

    feature_drift: dict[str, Any] = {}
    drifted_features: list[str] = []

    for col in monitored_features:
        ref_series = reference_df[col]
        cur_series = current_df[col]
        ref_missing = float(ref_series.isna().mean())
        cur_missing = float(cur_series.isna().mean())

        ks_stat, p_val = ks_2samp(
            ref_series.dropna().astype(float),
            cur_series.dropna().astype(float),
        )
        psi = compute_psi(ref_series, cur_series)
        is_drifted = bool((p_val < p_threshold) or (psi >= psi_critical))
        if is_drifted:
            drifted_features.append(col)

        feature_drift[col] = {
            "reference_mean": round(float(ref_series.mean()), 4),
            "current_mean": round(float(cur_series.mean()), 4),
            "reference_std": round(float(ref_series.std(ddof=1)), 4),
            "current_std": round(float(cur_series.std(ddof=1)), 4),
            "reference_missing_share": round(ref_missing, 4),
            "current_missing_share": round(cur_missing, 4),
            "missing_threshold_exceeded": cur_missing > max_missing_share,
            "ks_statistic": round(float(ks_stat), 6),
            "ks_p_value": round(float(p_val), 6),
            "psi": psi,
            "drift_detected": is_drifted,
        }

    # Categorical missingness check (e.g. Gender)
    categorical_summary: dict[str, Any] = {}
    for col in categorical_features:
        if col in reference_df.columns and col in current_df.columns:
            categorical_summary[col] = {
                "reference_counts": {
                    str(k): int(v) for k, v in reference_df[col].value_counts().items()
                },
                "current_counts": {
                    str(k): int(v) for k, v in current_df[col].value_counts().items()
                },
                "current_missing_share": round(float(current_df[col].isna().mean()), 4),
            }

    # Evidently Report generation across monitored numerical + categorical columns
    eval_cols = [
        c
        for c in [*monitored_features, *categorical_features]
        if c in reference_df.columns and c in current_df.columns
    ]
    evidently_snapshot = Report([DataDriftPreset()]).run(
        current_data=current_df[eval_cols],
        reference_data=reference_df[eval_cols],
    )

    resolved_html = resolve_path(html_report_path or params["monitoring"]["drift_report_html_path"])
    resolved_json = resolve_path(json_report_path or params["monitoring"]["drift_report_json_path"])
    resolved_html.parent.mkdir(parents=True, exist_ok=True)
    resolved_json.parent.mkdir(parents=True, exist_ok=True)

    evidently_snapshot.save_html(str(resolved_html))
    evidently_dict = evidently_snapshot.dict()

    segment_drift = _compute_segment_distribution_drift(
        reference_df=reference_df,
        current_df=current_df,
        bundle_path=resolve_path(params["artifacts"]["model_bundle_path"]),
    )

    generated_at_utc = datetime.now(UTC).isoformat()
    dataset_drift_detected = len(drifted_features) > 0

    report_payload: dict[str, Any] = {
        "generated_at_utc": generated_at_utc,
        "reference_row_count": int(len(reference_df)),
        "current_row_count": int(len(current_df)),
        "dataset_drift_detected": dataset_drift_detected,
        "drifted_features": drifted_features,
        "thresholds": {
            "ks_p_value_threshold": p_threshold,
            "psi_critical_threshold": psi_critical,
            "max_missing_share": max_missing_share,
        },
        "feature_drift": feature_drift,
        "categorical_summary": categorical_summary,
        "segment_distribution_drift": segment_drift,
        "evidently_metrics_count": len(evidently_dict.get("metrics", [])),
    }

    with resolved_json.open("w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    logger.info(
        "Drift monitoring complete (drifted_features=%s). Reports saved to %s and %s",
        drifted_features,
        resolved_json,
        resolved_html,
    )
    return DriftMonitoringResult(
        generated_at_utc=generated_at_utc,
        reference_row_count=int(len(reference_df)),
        current_row_count=int(len(current_df)),
        dataset_drift_detected=dataset_drift_detected,
        drifted_features=drifted_features,
        json_report_path=str(resolved_json),
        html_report_path=str(resolved_html),
    )


def main() -> None:
    """CLI entrypoint for data & model drift monitoring."""
    res = run_drift_monitoring()
    logger.info("Drift summary: %s", json.dumps(asdict(res)))


if __name__ == "__main__":
    main()
