"""MLflow experiment tracking, comparison, and versioned model registration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.inference import predict_from_bundle
from src.training.experiment import CandidateEvaluation
from src.training.train import TrainingResult
from src.utils.config import load_params, resolve_path
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class SegmentationPyfuncModel(mlflow.pyfunc.PythonModel):
    """Version-compatible MLflow PyFunc wrapper bundling preprocessor + KMeans model."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        bundle_file = context.artifacts["segmentation_bundle"]
        self.bundle = joblib.load(bundle_file)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        results = predict_from_bundle(self.bundle, model_input)
        return pd.DataFrame(results)


@dataclass(frozen=True)
class RegistryResult:
    """Summary of MLflow experiment tracking and model registration."""

    tracking_uri: str
    experiment_name: str
    parent_run_id: str
    production_run_id: str
    registered_model_name: str
    model_version: str | None
    approval_status: str
    alias_assigned: str | None
    logged_grid_runs: int


def _configure_mlflow(params: dict[str, Any]) -> tuple[str, str, MlflowClient]:
    mlflow_cfg = params["mlflow"]
    tracking_uri = str(mlflow_cfg["tracking_uri"])
    if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
        db_rel = tracking_uri.removeprefix("sqlite:///")
        db_abs = resolve_path(db_rel)
        db_abs.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{db_abs.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = str(mlflow_cfg["experiment_name"])
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)
    return tracking_uri, experiment_name, client


def track_and_register(
    training_result: TrainingResult,
    evaluations: list[CandidateEvaluation],
    evaluation_payload: dict[str, Any],
    params_path: str | Path | None = None,
    log_all_grid_runs: bool = True,
) -> RegistryResult:
    """Log experiments to MLflow, register bundled model, and enforce approval metadata."""
    params = load_params(params_path)
    tracking_uri, experiment_name, client = _configure_mlflow(params)
    registered_model_name = str(params["mlflow"]["registered_model_name"])

    bundle_path = Path(training_result.bundle_path)
    metadata_path = Path(training_result.metadata_path)
    eval_report_path = Path(training_result.evaluation_report_path)
    profiles_csv_path = Path(training_result.cluster_profiles_path)
    preprocessor_path = resolve_path(params["artifacts"]["preprocessor_path"])
    quality_report_path = resolve_path(params["artifacts"]["quality_report_path"])

    logged_grid_runs = 0
    parent_run_name = (
        f"kmeans-pipeline-v{training_result.model_version}-k{training_result.selected_k}"
    )

    with mlflow.start_run(run_name=parent_run_name) as parent_run:
        parent_run_id = parent_run.info.run_id
        mlflow.set_tags(
            {
                "pipeline_stage": "training_and_selection",
                "model_version": training_result.model_version,
                "selected_feature_set": training_result.selected_feature_set,
                "selected_scaling": training_result.selected_scaling_method,
            }
        )

        # Log Optuna summary on parent run
        optuna_info = evaluation_payload.get("optuna_study", {})
        if optuna_info:
            mlflow.log_param("optuna_n_trials", optuna_info.get("n_trials", 0))
            mlflow.log_metric("optuna_best_composite_score", optuna_info.get("best_value", 0.0))

        # Log every evaluated grid configuration as a nested child run for comparison
        if log_all_grid_runs:
            for cand in evaluations:
                is_winner = (
                    cand.feature_set == training_result.selected_feature_set
                    and cand.scaling_method == training_result.selected_scaling_method
                    and cand.k == training_result.selected_k
                )
                child_name = f"{cand.feature_set}_{cand.scaling_method}_k{cand.k}"
                with mlflow.start_run(run_name=child_name, nested=True):
                    mlflow.log_params(
                        {
                            "feature_set": cand.feature_set,
                            "feature_columns": ",".join(cand.feature_columns),
                            "num_features": len(cand.feature_columns),
                            "scaling_method": cand.scaling_method,
                            "n_clusters": cand.k,
                            "n_init": cand.n_init,
                            "max_iter": cand.max_iter,
                            "random_state": cand.random_state,
                            "is_selected_candidate": is_winner,
                            "meets_selection_criteria": cand.meets_criteria,
                        }
                    )
                    metrics_to_log: dict[str, float] = {
                        "inertia": float(cand.inertia),
                        "silhouette_score": float(cand.silhouette_score),
                        "calinski_harabasz_score": float(cand.calinski_harabasz_score),
                        "davies_bouldin_score": float(cand.davies_bouldin_score),
                        "min_cluster_size_pct": float(cand.min_cluster_size_pct),
                        "max_cluster_size_pct": float(cand.max_cluster_size_pct),
                        "mean_stability_ari": float(cand.mean_stability_ari),
                    }
                    for cid, csize in cand.cluster_sizes.items():
                        metrics_to_log[f"cluster_{cid}_size"] = float(csize)
                    mlflow.log_metrics(metrics_to_log)
                    logged_grid_runs += 1

        # Log the selected production candidate run with full artifacts & model registry entry
        prod_run_name = (
            f"selected_{training_result.selected_feature_set}_"
            f"{training_result.selected_scaling_method}_k{training_result.selected_k}"
        )
        with mlflow.start_run(run_name=prod_run_name, nested=True) as prod_run:
            production_run_id = prod_run.info.run_id
            mlflow.log_params(
                {
                    "feature_set": training_result.selected_feature_set,
                    "feature_columns": ",".join(training_result.selected_feature_columns),
                    "scaling_method": training_result.selected_scaling_method,
                    "n_clusters": training_result.selected_k,
                    "random_state": params["training"]["random_state"],
                    "n_init": params["training"]["n_init"],
                    "max_iter": params["training"]["max_iter"],
                    "model_version": training_result.model_version,
                }
            )

            final_metrics = evaluation_payload["final_metrics"]
            prod_metrics: dict[str, float] = {
                "inertia": float(final_metrics["inertia"]),
                "silhouette_score": float(final_metrics["silhouette_score"]),
                "calinski_harabasz_score": float(final_metrics["calinski_harabasz_score"]),
                "davies_bouldin_score": float(final_metrics["davies_bouldin_score"]),
                "mean_stability_ari": float(final_metrics["mean_stability_ari"]),
                "min_stability_ari": float(final_metrics["min_stability_ari"]),
                "min_cluster_size_pct": float(final_metrics["min_cluster_size_pct"]),
                "max_cluster_size_pct": float(final_metrics["max_cluster_size_pct"]),
            }
            for cid, csize in final_metrics["cluster_sizes"].items():
                prod_metrics[f"cluster_{cid}_size"] = float(csize)
            mlflow.log_metrics(prod_metrics)

            # Log reports, preprocessing artifact, and plots
            for file_path, artifact_sub in [
                (eval_report_path, "reports"),
                (profiles_csv_path, "reports"),
                (quality_report_path, "reports"),
                (metadata_path, "model_artifacts"),
                (preprocessor_path, "model_artifacts"),
                (bundle_path, "model_artifacts"),
            ]:
                if file_path.exists():
                    mlflow.log_artifact(str(file_path), artifact_path=artifact_sub)

            for plot_file in training_result.plot_paths:
                p = Path(plot_file)
                if p.exists():
                    mlflow.log_artifact(str(p), artifact_path="plots")

            # Build signature and log version-compatible PyFunc bundle
            sample_input = pd.DataFrame(
                [
                    {
                        "Age": 25.0,
                        "Annual Income (k$)": 40.0,
                        "Spending Score (1-100)": 75.0,
                    }
                ]
            )[training_result.selected_feature_columns]
            bundle = joblib.load(bundle_path)
            sample_output = pd.DataFrame(predict_from_bundle(bundle, sample_input))
            signature = infer_signature(sample_input, sample_output)

            model_info = mlflow.pyfunc.log_model(
                name="customer_segmentation_model",
                python_model=SegmentationPyfuncModel(),
                artifacts={"segmentation_bundle": str(bundle_path)},
                signature=signature,
                input_example=sample_input,
            )

            approval_status = (
                "approved" if training_result.meets_selection_criteria else "rejected"
            )
            registered_version: str | None = None
            alias_assigned: str | None = None

            if training_result.meets_selection_criteria:
                reg = mlflow.register_model(
                    model_uri=model_info.model_uri,
                    name=registered_model_name,
                )
                registered_version = str(reg.version)
                alias_assigned = "production"
                client.set_registered_model_alias(
                    name=registered_model_name,
                    alias=alias_assigned,
                    version=registered_version,
                )
                client.set_model_version_tag(
                    name=registered_model_name,
                    version=registered_version,
                    key="approval_status",
                    value=approval_status,
                )
                client.set_model_version_tag(
                    name=registered_model_name,
                    version=registered_version,
                    key="silhouette_score",
                    value=str(training_result.silhouette_score),
                )
                client.set_model_version_tag(
                    name=registered_model_name,
                    version=registered_version,
                    key="scaling_method",
                    value=training_result.selected_scaling_method,
                )
                client.set_model_version_tag(
                    name=registered_model_name,
                    version=registered_version,
                    key="n_clusters",
                    value=str(training_result.selected_k),
                )
                client.set_model_version_tag(
                    name=registered_model_name,
                    version=registered_version,
                    key="feature_columns",
                    value=",".join(training_result.selected_feature_columns),
                )
                client.update_model_version(
                    name=registered_model_name,
                    version=registered_version,
                    description=(
                        f"KMeans (K={training_result.selected_k}, "
                        f"scaler={training_result.selected_scaling_method}, "
                        f"silhouette={training_result.silhouette_score:.4f}, "
                        f"stability_ari={training_result.mean_stability_ari:.4f}). "
                        f"Includes version-compatible fitted preprocessor."
                    ),
                )
            else:
                mlflow.set_tag("approval_status", approval_status)
                logger.warning(
                    "Model did NOT pass selection criteria and was NOT promoted to registry."
                )

    result = RegistryResult(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        parent_run_id=parent_run_id,
        production_run_id=production_run_id,
        registered_model_name=registered_model_name,
        model_version=registered_version,
        approval_status=approval_status,
        alias_assigned=alias_assigned,
        logged_grid_runs=logged_grid_runs,
    )
    logger.info("MLflow tracking & registry complete: %s", json.dumps(asdict(result)))
    return result


def compare_experiments(
    top_n: int = 10,
    params_path: str | Path | None = None,
) -> pd.DataFrame:
    """Query MLflow tracking store and return top runs sorted by silhouette_score."""
    params = load_params(params_path)
    _, experiment_name, _ = _configure_mlflow(params)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return pd.DataFrame()
    runs_df = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.silhouette_score DESC"],
        max_results=top_n,
    )
    return runs_df


def main() -> None:
    """Run Phase 3 training and Phase 4 MLflow tracking + registration end-to-end."""
    from src.training.train import run_training

    training_result, evaluations, eval_payload = run_training()
    track_and_register(
        training_result=training_result,
        evaluations=evaluations,
        evaluation_payload=eval_payload,
    )


if __name__ == "__main__":
    main()
