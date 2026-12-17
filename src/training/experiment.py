"""Systematic K-Means grid search and Optuna hyperparameter experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna
import pandas as pd
from sklearn.cluster import KMeans

from src.evaluation.evaluate import compute_clustering_metrics
from src.features.feature_engineering import get_feature_columns
from src.preprocessing.preprocess import fit_preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class CandidateEvaluation:
    """Evaluation output for a single K-Means experiment configuration."""

    feature_set: str
    feature_columns: list[str]
    scaling_method: str
    k: int
    n_init: int
    max_iter: int
    random_state: int
    inertia: float
    silhouette_score: float
    calinski_harabasz_score: float
    davies_bouldin_score: float
    min_cluster_size: int
    max_cluster_size: int
    min_cluster_size_pct: float
    max_cluster_size_pct: float
    mean_stability_ari: float
    min_stability_ari: float
    cluster_sizes: dict[int, int]
    meets_criteria: bool
    rejection_reasons: list[str]


def check_selection_criteria(
    metrics: dict[str, Any],
    criteria: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify whether a candidate model satisfies documented selection thresholds."""
    reasons: list[str] = []
    min_sil = float(criteria.get("min_silhouette_score", 0.30))
    min_size_pct = float(criteria.get("min_cluster_size_pct", 0.05))
    max_size_pct = float(criteria.get("max_cluster_size_pct", 0.60))
    min_ari = float(criteria.get("min_stability_ari", 0.85))

    if metrics["silhouette_score"] < min_sil:
        reasons.append(f"silhouette_score {metrics['silhouette_score']:.4f} < {min_sil:.2f}")
    if metrics["min_cluster_size_pct"] < min_size_pct:
        reasons.append(
            f"min_cluster_size_pct {metrics['min_cluster_size_pct']:.4f} < {min_size_pct:.2f}"
        )
    if metrics["max_cluster_size_pct"] > max_size_pct:
        reasons.append(
            f"max_cluster_size_pct {metrics['max_cluster_size_pct']:.4f} > {max_size_pct:.2f}"
        )
    if metrics["mean_stability_ari"] < min_ari:
        reasons.append(f"mean_stability_ari {metrics['mean_stability_ari']:.4f} < {min_ari:.2f}")

    return len(reasons) == 0, reasons


def run_grid_experiments(
    validated_df: pd.DataFrame,
    params: dict[str, Any],
    params_path: str | None = None,
) -> tuple[list[CandidateEvaluation], pd.DataFrame]:
    """Evaluate K=2..10 across primary/comparison feature sets and Standard/Robust scalers."""
    training_cfg = params["training"]
    features_cfg = params["features"]
    candidate_ks: list[int] = [int(k) for k in training_cfg["candidate_k"]]
    scaling_methods: list[str] = list(features_cfg["scaling_methods"])
    n_init = int(training_cfg["n_init"])
    max_iter = int(training_cfg["max_iter"])
    random_state = int(training_cfg["random_state"])
    stability_seeds: list[int] = [int(s) for s in training_cfg["stability_seeds"]]
    criteria: dict[str, Any] = dict(training_cfg["selection_criteria"])

    evaluations: list[CandidateEvaluation] = []
    for feature_set_name in ("primary", "comparison"):
        feature_cols = get_feature_columns(feature_set_name, params_path=params_path)
        for scaling_method in scaling_methods:
            _, X_scaled = fit_preprocessor(
                validated_df,
                feature_columns=feature_cols,
                scaling_method=scaling_method,
            )
            for k in candidate_ks:
                model = KMeans(
                    n_clusters=k,
                    n_init=n_init,
                    max_iter=max_iter,
                    random_state=random_state,
                )
                model.fit(X_scaled)
                metrics = compute_clustering_metrics(
                    X_scaled=X_scaled,
                    model=model,
                    stability_seeds=stability_seeds,
                    n_init=n_init,
                    max_iter=max_iter,
                )
                meets, reasons = check_selection_criteria(metrics, criteria)
                evaluations.append(
                    CandidateEvaluation(
                        feature_set=feature_set_name,
                        feature_columns=feature_cols,
                        scaling_method=scaling_method,
                        k=k,
                        n_init=n_init,
                        max_iter=max_iter,
                        random_state=random_state,
                        inertia=metrics["inertia"],
                        silhouette_score=metrics["silhouette_score"],
                        calinski_harabasz_score=metrics["calinski_harabasz_score"],
                        davies_bouldin_score=metrics["davies_bouldin_score"],
                        min_cluster_size=metrics["min_cluster_size"],
                        max_cluster_size=metrics["max_cluster_size"],
                        min_cluster_size_pct=metrics["min_cluster_size_pct"],
                        max_cluster_size_pct=metrics["max_cluster_size_pct"],
                        mean_stability_ari=metrics["mean_stability_ari"],
                        min_stability_ari=metrics["min_stability_ari"],
                        cluster_sizes=metrics["cluster_sizes"],
                        meets_criteria=meets,
                        rejection_reasons=reasons,
                    )
                )

    grid_records = [
        {
            "feature_set": e.feature_set,
            "num_features": len(e.feature_columns),
            "scaling_method": e.scaling_method,
            "k": e.k,
            "inertia": e.inertia,
            "silhouette_score": e.silhouette_score,
            "calinski_harabasz_score": e.calinski_harabasz_score,
            "davies_bouldin_score": e.davies_bouldin_score,
            "min_cluster_size": e.min_cluster_size,
            "max_cluster_size": e.max_cluster_size,
            "min_cluster_size_pct": e.min_cluster_size_pct,
            "max_cluster_size_pct": e.max_cluster_size_pct,
            "mean_stability_ari": e.mean_stability_ari,
            "min_stability_ari": e.min_stability_ari,
            "meets_criteria": e.meets_criteria,
        }
        for e in evaluations
    ]
    return evaluations, pd.DataFrame(grid_records)


def run_optuna_study(
    validated_df: pd.DataFrame,
    params: dict[str, Any],
    params_path: str | None = None,
) -> dict[str, Any]:
    """Run lightweight Optuna search over scaler, k, and KMeans init for primary 3D features."""
    training_cfg = params["training"]
    random_state = int(training_cfg["random_state"])
    n_trials = int(training_cfg.get("optuna_n_trials", 18))
    candidate_ks: list[int] = [int(k) for k in training_cfg["candidate_k"]]
    scaling_methods: list[str] = list(params["features"]["scaling_methods"])
    stability_seeds: list[int] = [int(s) for s in training_cfg["stability_seeds"]]
    criteria: dict[str, Any] = dict(training_cfg["selection_criteria"])
    feature_cols = get_feature_columns("primary", params_path=params_path)

    # Precompute scaled matrices to avoid redundant work inside trials
    scaled_cache = {
        method: fit_preprocessor(validated_df, feature_cols, scaling_method=method)[1]
        for method in scaling_methods
    }

    def objective(trial: optuna.Trial) -> float:
        scaling_method = trial.suggest_categorical("scaling_method", scaling_methods)
        k = trial.suggest_int("k", min(candidate_ks), max(candidate_ks))
        init_method = trial.suggest_categorical("init", ["k-means++", "random"])
        n_init = trial.suggest_int("n_init", 10, 30, step=5)

        X_scaled = scaled_cache[scaling_method]
        model = KMeans(
            n_clusters=k,
            init=init_method,
            n_init=n_init,
            max_iter=int(training_cfg["max_iter"]),
            random_state=random_state,
        )
        model.fit(X_scaled)
        metrics = compute_clustering_metrics(
            X_scaled=X_scaled,
            model=model,
            stability_seeds=stability_seeds,
            n_init=n_init,
            max_iter=int(training_cfg["max_iter"]),
        )
        meets, _ = check_selection_criteria(metrics, criteria)
        # Composite score rewards silhouette + stability, penalizing unbalanced/failed candidates
        penalty = 0.0 if meets else 0.15
        score = 0.7 * metrics["silhouette_score"] + 0.3 * metrics["mean_stability_ari"] - penalty
        trial.set_user_attr("silhouette_score", metrics["silhouette_score"])
        trial.set_user_attr("mean_stability_ari", metrics["mean_stability_ari"])
        trial.set_user_attr("inertia", metrics["inertia"])
        trial.set_user_attr("meets_criteria", meets)
        return float(score)

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return {
        "n_trials": len(study.trials),
        "best_value": round(float(study.best_value), 6),
        "best_params": dict(study.best_params),
        "best_trial_attrs": dict(study.best_trial.user_attrs),
    }
