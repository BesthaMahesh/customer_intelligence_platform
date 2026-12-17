"""Phase 3 K-Means training, model selection, profiling, and artifact generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans

from src.evaluation.evaluate import (
    compute_clustering_metrics,
    generate_cluster_profiles,
    generate_evaluation_plots,
)
from src.features.feature_engineering import assign_age_group
from src.inference import predict_from_bundle as predict_from_bundle
from src.preprocessing.preprocess import fit_preprocessor, save_preprocessor
from src.training.experiment import (
    CandidateEvaluation,
    run_grid_experiments,
    run_optuna_study,
)
from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Structured output returned by the K-Means training pipeline."""

    selected_feature_set: str
    selected_feature_columns: list[str]
    selected_scaling_method: str
    selected_k: int
    silhouette_score: float
    inertia: float
    mean_stability_ari: float
    meets_selection_criteria: bool
    model_version: str
    bundle_path: str
    metadata_path: str
    evaluation_report_path: str
    cluster_profiles_path: str
    segments_csv_path: str
    plot_paths: list[str]
    trained_at_utc: str


def select_best_candidate(
    evaluations: list[CandidateEvaluation],
    feature_set: str = "primary",
) -> CandidateEvaluation:
    """Select the winning K-Means candidate using Silhouette, balance, and stability."""
    scoped = [e for e in evaluations if e.feature_set == feature_set]
    eligible = [e for e in scoped if e.meets_criteria]
    pool = eligible if eligible else scoped

    if not pool:
        raise RuntimeError(f"No candidate evaluations found for feature_set='{feature_set}'.")

    # Prefer well-separated, stable configs (avoid trivial K=2 when higher K qualifies)
    def rank_key(candidate: CandidateEvaluation) -> tuple[bool, float, float, int]:
        multi_segment_bonus = 0.03 if candidate.k >= 4 else 0.0
        composite = (
            candidate.silhouette_score
            + 0.20 * candidate.mean_stability_ari
            + multi_segment_bonus
        )
        return (
            candidate.meets_criteria,
            round(composite, 6),
            candidate.silhouette_score,
            candidate.k,
        )

    return max(pool, key=rank_key)


def _summarize_comparisons(
    grid_df: pd.DataFrame,
    selected: CandidateEvaluation,
) -> dict[str, Any]:
    """Build factual summaries comparing 2-feature vs 3-feature and Standard vs Robust scalers."""
    best_by_feature_set: dict[str, Any] = {}
    for fset, grp in grid_df.groupby("feature_set"):
        best_row = grp.sort_values("silhouette_score", ascending=False).iloc[0]
        best_by_feature_set[str(fset)] = {
            "best_k_by_silhouette": int(best_row["k"]),
            "best_scaling_method": str(best_row["scaling_method"]),
            "best_silhouette_score": float(best_row["silhouette_score"]),
            "inertia": float(best_row["inertia"]),
            "mean_stability_ari": float(best_row["mean_stability_ari"]),
        }

    best_by_scaler: dict[str, Any] = {}
    primary_df = grid_df[grid_df["feature_set"] == "primary"]
    for scaler, grp in primary_df.groupby("scaling_method"):
        best_row = grp.sort_values("silhouette_score", ascending=False).iloc[0]
        best_by_scaler[str(scaler)] = {
            "best_k_by_silhouette": int(best_row["k"]),
            "best_silhouette_score": float(best_row["silhouette_score"]),
            "inertia": float(best_row["inertia"]),
            "mean_stability_ari": float(best_row["mean_stability_ari"]),
        }

    return {
        "feature_set_comparison": best_by_feature_set,
        "primary_scaler_comparison": best_by_scaler,
        "selection_rationale": (
            f"Selected {selected.feature_set} 3-feature model ({selected.feature_columns}) with "
            f"{selected.scaling_method} scaling and K={selected.k} clusters because it aligns "
            f"with the Age + Income + Spending API serving contract while achieving "
            f"silhouette_score={selected.silhouette_score:.4f}, "
            f"mean_stability_ari={selected.mean_stability_ari:.4f}, and balanced cluster sizes "
            f"({selected.min_cluster_size_pct * 100:.1f}% to "
            f"{selected.max_cluster_size_pct * 100:.1f}%). "
            f"While the 2-feature (Income + Spending) experiment can yield higher geometric 2D "
            f"silhouette separation by ignoring Age, the 3-feature model preserves age-based "
            f"segmentation among middle-income shoppers for richer marketing profiles."
        ),
    }


def run_training(
    validated_parquet_path: str | Path | None = None,
    params_path: str | Path | None = None,
) -> tuple[TrainingResult, list[CandidateEvaluation], dict[str, Any]]:
    """Execute Phase 3 training, evaluation, profiling, plotting, and artifact saving."""
    params = load_params(params_path)
    data_cfg = params["data"]
    training_cfg = params["training"]
    artifacts_cfg = params["artifacts"]
    project_version = str(params["project"]["version"])

    resolved_validated = resolve_path(validated_parquet_path or data_cfg["validated_parquet_path"])
    if not resolved_validated.exists():
        raise FileNotFoundError(f"Validated dataset not found: {resolved_validated}")

    df = pd.read_parquet(resolved_validated)
    logger.info("Loaded validated dataset (%d rows) for Phase 3 training.", len(df))

    # 1. Systematic grid evaluation (K=2..10 x Standard/Robust x 3-feature/2-feature)
    evaluations, grid_df = run_grid_experiments(df, params=params, params_path=params_path)

    # 2. Optuna experiment on primary 3-feature space
    optuna_summary = run_optuna_study(df, params=params, params_path=params_path)

    # 3. Select winning production candidate from primary 3-feature space
    selected = select_best_candidate(evaluations, feature_set="primary")
    logger.info(
        "Selected model: feature_set=%s, scaler=%s, K=%d, silhouette=%.4f, stability_ari=%.4f",
        selected.feature_set,
        selected.scaling_method,
        selected.k,
        selected.silhouette_score,
        selected.mean_stability_ari,
    )

    # 4. Fit exact preprocessor & KMeans model cleanly together
    preprocessor, X_scaled = fit_preprocessor(
        df,
        feature_columns=selected.feature_columns,
        scaling_method=selected.scaling_method,
    )
    final_model = KMeans(
        n_clusters=selected.k,
        n_init=selected.n_init,
        max_iter=selected.max_iter,
        random_state=selected.random_state,
    )
    final_model.fit(X_scaled)
    final_metrics = compute_clustering_metrics(
        X_scaled=X_scaled,
        model=final_model,
        stability_seeds=[int(s) for s in training_cfg["stability_seeds"]],
        n_init=selected.n_init,
        max_iter=selected.max_iter,
    )

    # 5. Profile clusters dynamically from actual centroids & generate segmented dataset
    segmented_df = df.copy()
    if "Age" in segmented_df.columns and "AgeGroup" not in segmented_df.columns:
        segmented_df["AgeGroup"] = assign_age_group(segmented_df["Age"])
    segmented_df["Cluster"] = final_model.labels_.astype(int)

    profiles_df = generate_cluster_profiles(segmented_df, cluster_col="Cluster")
    name_map = dict(zip(profiles_df["cluster_id"], profiles_df["segment_name"], strict=True))
    segmented_df["SegmentName"] = segmented_df["Cluster"].map(name_map)

    # 6. Persist plots
    plots_dir = resolve_path(artifacts_cfg["plots_dir"])
    plot_paths = generate_evaluation_plots(
        grid_df=grid_df,
        segmented_df=segmented_df,
        profiles_df=profiles_df,
        selected_feature_set=selected.feature_set,
        selected_scaling=selected.scaling_method,
        selected_k=selected.k,
        plots_dir=plots_dir,
    )

    # 7. Save model bundle, preprocessor, metadata, evaluation report, profiles, and segments CSV
    trained_at_utc = datetime.now(UTC).isoformat()
    bundle_path = resolve_path(artifacts_cfg["model_bundle_path"])
    preprocessor_path = resolve_path(artifacts_cfg["preprocessor_path"])
    metadata_path = resolve_path(artifacts_cfg["model_metadata_path"])
    evaluation_report_path = resolve_path(artifacts_cfg["evaluation_report_path"])
    cluster_profiles_path = resolve_path(artifacts_cfg["cluster_profiles_path"])
    segments_csv_path = resolve_path(data_cfg["segments_path"])

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_report_path.parent.mkdir(parents=True, exist_ok=True)
    segments_csv_path.parent.mkdir(parents=True, exist_ok=True)

    profiles_records = profiles_df.to_dict(orient="records")
    segment_profiles_map = {int(row["cluster_id"]): row for row in profiles_records}

    # Compute cluster centroids in original feature units for dashboard & API inspection
    scaler_step = preprocessor.named_steps["preprocessor"].named_transformers_["numeric_scaler"]
    centroids_original = scaler_step.inverse_transform(final_model.cluster_centers_)
    centroids_map = {
        int(cid): {
            col: round(float(centroids_original[cid, idx]), 4)
            for idx, col in enumerate(selected.feature_columns)
        }
        for cid in range(selected.k)
    }

    bundle_payload = {
        "model": final_model,
        "preprocessor": preprocessor,
        "feature_columns": list(selected.feature_columns),
        "scaling_method": selected.scaling_method,
        "n_clusters": int(selected.k),
        "random_state": int(selected.random_state),
        "n_init": int(selected.n_init),
        "segment_profiles": segment_profiles_map,
        "centroids_original": centroids_map,
        "metrics": final_metrics,
        "model_version": project_version,
        "trained_at_utc": trained_at_utc,
    }
    joblib.dump(bundle_payload, bundle_path)

    # Keep standalone preprocessor synchronized with the selected production model
    save_preprocessor(
        pipeline=preprocessor,
        feature_columns=selected.feature_columns,
        scaling_method=selected.scaling_method,
        output_path=preprocessor_path,
    )

    profiles_df.to_csv(cluster_profiles_path, index=False)
    segmented_df.to_csv(segments_csv_path, index=False)

    comparisons = _summarize_comparisons(grid_df, selected)
    evaluation_payload: dict[str, Any] = {
        "trained_at_utc": trained_at_utc,
        "model_version": project_version,
        "selected_configuration": {
            "feature_set": selected.feature_set,
            "feature_columns": selected.feature_columns,
            "scaling_method": selected.scaling_method,
            "n_clusters": selected.k,
            "n_init": selected.n_init,
            "max_iter": selected.max_iter,
            "random_state": selected.random_state,
            "meets_selection_criteria": selected.meets_criteria,
            "rejection_reasons": selected.rejection_reasons,
        },
        "final_metrics": final_metrics,
        "centroids_original": centroids_map,
        "comparisons": comparisons,
        "optuna_study": optuna_summary,
        "grid_experiments": [asdict(e) for e in evaluations],
        "cluster_profiles": profiles_records,
        "plots": [Path(p).name for p in plot_paths],
    }

    with evaluation_report_path.open("w", encoding="utf-8") as handle:
        json.dump(evaluation_payload, handle, indent=2)

    model_metadata: dict[str, Any] = {
        "model_name": params["mlflow"]["registered_model_name"],
        "model_version": project_version,
        "algorithm": "KMeans",
        "trained_at_utc": trained_at_utc,
        "feature_columns": selected.feature_columns,
        "scaling_method": selected.scaling_method,
        "n_clusters": int(selected.k),
        "random_state": int(selected.random_state),
        "n_init": int(selected.n_init),
        "metrics": final_metrics,
        "meets_selection_criteria": selected.meets_criteria,
        "centroids_original": centroids_map,
        "segment_profiles": segment_profiles_map,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(model_metadata, handle, indent=2)

    result = TrainingResult(
        selected_feature_set=selected.feature_set,
        selected_feature_columns=selected.feature_columns,
        selected_scaling_method=selected.scaling_method,
        selected_k=int(selected.k),
        silhouette_score=float(final_metrics["silhouette_score"]),
        inertia=float(final_metrics["inertia"]),
        mean_stability_ari=float(final_metrics["mean_stability_ari"]),
        meets_selection_criteria=selected.meets_criteria,
        model_version=project_version,
        bundle_path=str(bundle_path),
        metadata_path=str(metadata_path),
        evaluation_report_path=str(evaluation_report_path),
        cluster_profiles_path=str(cluster_profiles_path),
        segments_csv_path=str(segments_csv_path),
        plot_paths=plot_paths,
        trained_at_utc=trained_at_utc,
    )
    logger.info("Phase 3 training complete. Artifacts saved under artifacts/ and data/features/.")
    return result, evaluations, evaluation_payload


def main() -> None:
    """CLI entrypoint for Phase 3 training."""
    result, _, _ = run_training()
    logger.info("Training summary: %s", json.dumps(asdict(result)))


if __name__ == "__main__":
    main()
