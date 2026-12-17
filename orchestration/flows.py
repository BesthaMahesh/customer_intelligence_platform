"""Prefect 3 workflow orchestrating ingestion, validation, preprocessing, training, and MLflow."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from prefect import flow, get_run_logger, task

from src.ingestion.ingestion import IngestionResult, run_ingestion
from src.preprocessing.preprocess import PreprocessingResult, run_preprocessing
from src.registry.model_registry import RegistryResult, track_and_register
from src.training.train import run_training
from src.validation.validate_data import DataValidationError, ValidationSummary, run_validation


@task(name="ingest-raw-data", retries=1, retry_delay_seconds=2)
def ingest_task() -> IngestionResult:
    """Ingest raw Mall_Customers.csv into Parquet with metadata and summary report."""
    logger = get_run_logger()
    result = run_ingestion()
    logger.info("Ingested %d rows from %s", result.row_count, result.raw_path)
    return result


@task(name="validate-customer-data")
def validate_task(ingestion_result: IngestionResult) -> ValidationSummary:
    """Validate ingested dataset; halts downstream training on DataValidationError."""
    logger = get_run_logger()
    try:
        summary = run_validation(input_parquet_path=ingestion_result.parquet_path)
    except DataValidationError:
        logger.error("Validation failed; stopping pipeline before preprocessing and training.")
        raise
    if not summary.passed:
        raise DataValidationError("Validation summary reported failure.")
    logger.info(
        "Validation passed (%d/%d expectations).",
        summary.expectations_passed,
        summary.expectations_total,
    )
    return summary


@task(name="preprocess-features")
def preprocess_task(validation_summary: ValidationSummary) -> PreprocessingResult:
    """Run feature selection, scaler comparison, and preprocessor artifact generation."""
    logger = get_run_logger()
    result = run_preprocessing(validated_parquet_path=validation_summary.validated_parquet_path)
    logger.info("Preprocessing complete using %s scaler.", result.scaling_method)
    return result


@task(name="train-and-evaluate-kmeans")
def train_task(
    validation_summary: ValidationSummary,
    preprocessing_result: PreprocessingResult,
) -> tuple[Any, list[Any], dict[str, Any]]:
    """Train K-Means candidates, select winning model, profile clusters, and generate plots."""
    logger = get_run_logger()
    logger.info("Starting training after preprocessing (%s).", preprocessing_result.scaling_method)
    result, evaluations, eval_payload = run_training(
        validated_parquet_path=validation_summary.validated_parquet_path
    )
    logger.info(
        "Selected K=%d (%s), silhouette=%.4f",
        result.selected_k,
        result.selected_scaling_method,
        result.silhouette_score,
    )
    return result, evaluations, eval_payload


@task(name="track-and-register-mlflow")
def register_task(training_outputs: tuple[Any, list[Any], dict[str, Any]]) -> RegistryResult:
    """Log experiments, artifacts, and register approved model version in MLflow."""
    logger = get_run_logger()
    training_result, evaluations, eval_payload = training_outputs
    registry_result = track_and_register(
        training_result=training_result,
        evaluations=evaluations,
        evaluation_payload=eval_payload,
    )
    logger.info(
        "Registered model '%s' version=%s status=%s",
        registry_result.registered_model_name,
        registry_result.model_version,
        registry_result.approval_status,
    )
    return registry_result


@flow(name="customer-intelligence-ml-pipeline")
def customer_intelligence_pipeline() -> dict[str, Any]:
    """End-to-end local Prefect workflow with strict validation gate."""
    ingestion_res = ingest_task()
    validation_res = validate_task(ingestion_res)
    preprocessing_res = preprocess_task(validation_res)
    training_outputs = train_task(validation_res, preprocessing_res)
    registry_res = register_task(training_outputs)

    training_result = training_outputs[0]
    return {
        "ingestion": asdict(ingestion_res),
        "validation": asdict(validation_res),
        "preprocessing": asdict(preprocessing_res),
        "training": asdict(training_result),
        "registry": asdict(registry_res),
    }


def main() -> None:
    """CLI entrypoint for local Prefect workflow execution."""
    summary = customer_intelligence_pipeline()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
