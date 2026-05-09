"""Centralized structured logging utilities for the MLOps system.

This module builds JSON logs with consistent fields so logs can be shipped
into observability stacks (ELK, OpenSearch, Datadog) without manual parsing.
"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils import load_config, project_root


class JsonLogFormatter(logging.Formatter):
    """Format log records as JSON for downstream log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "service": getattr(record, "service", record.name),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        for key, value in record.__dict__.items():
            if key.startswith("_") or key in {
                "name",
                "msg",
                "args",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "exc_info",
                "exc_text",
                "stack_info",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
            }:
                continue
            payload[key] = value

        return json.dumps(payload, default=str)


def _resolve_log_path(log_key: str) -> Path:
    config = load_config()
    root = project_root()
    log_path = config["logging"][log_key]
    return root / log_path


def _build_handler(path: Path) -> RotatingFileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=5_000_000, backupCount=5)
    handler.setFormatter(JsonLogFormatter())
    return handler


def get_logger(service_name: str, log_key: str, level: int = logging.INFO) -> logging.Logger:
    """Create (or retrieve) a named logger wired for JSON logging.

    The logger emits both to console and a rotating file, mirroring real
    production setups where developers want readable stdout plus durable files.
    """

    logger = logging.getLogger(service_name)
    if logger.handlers:
        return logger

    logger.setLevel(level)

    file_handler = _build_handler(_resolve_log_path(log_key))
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(JsonLogFormatter())

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger


def log_event(logger: logging.Logger, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
    """Emit a structured info log with optional extra context."""

    if extra:
        logger.info(message, extra=extra)
    else:
        logger.info(message)
