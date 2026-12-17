"""Structured logging setup for pipeline, API, and monitoring modules."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def setup_logging(
    level: str | None = None,
    log_file: str | Path | None = None,
) -> None:
    """Configure root logging with consistent formatting for console and optional file output."""
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Avoid duplicate handlers when called multiple times across modules or tests
    if not root_logger.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_files = {
            getattr(h, "baseFilename", None) for h in root_logger.handlers
        }
        if str(path.resolve()) not in existing_files:
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a configured module logger."""
    setup_logging()
    return logging.getLogger(name)
