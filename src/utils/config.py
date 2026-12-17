"""Configuration management backed by params.yaml and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory using relative traversal or PROJECT_ROOT."""
    env_root = os.getenv("PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def resolve_path(relative_or_absolute: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to project root unless already absolute."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    root = base_dir.resolve() if base_dir is not None else get_project_root()
    return (root / path).resolve()


def load_params(params_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration dictionary from params.yaml and apply env overrides."""
    target = (
        resolve_path(params_path)
        if params_path is not None
        else get_project_root() / "params.yaml"
    )
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    with target.open("r", encoding="utf-8") as handle:
        params: dict[str, Any] = yaml.safe_load(handle) or {}

    if os.getenv("MLFLOW_TRACKING_URI"):
        params.setdefault("mlflow", {})["tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]
    if os.getenv("MLFLOW_EXPERIMENT_NAME"):
        params.setdefault("mlflow", {})["experiment_name"] = os.environ["MLFLOW_EXPERIMENT_NAME"]
    if os.getenv("API_BASE_URL"):
        params.setdefault("dashboard", {})["api_base_url"] = os.environ["API_BASE_URL"]

    return params
