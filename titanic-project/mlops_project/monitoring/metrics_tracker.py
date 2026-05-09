"""Metrics tracking for operational, ML, and business-level signals."""

from __future__ import annotations

import time
from typing import Dict

import psutil

from src.utils import load_config, project_root
from utils.metrics_utils import persist_metrics_csv, persist_metrics_json
from utils.logger import get_logger


def collect_system_metrics() -> Dict[str, float]:
    """Capture CPU and memory stats used by infra monitoring."""

    return {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_percent": psutil.virtual_memory().percent,
    }


def run_metrics_snapshot() -> Dict:
    config = load_config()
    logger = get_logger("metrics_service", "metrics_log")

    payload = {
        "timestamp": time.time(),
        "system": collect_system_metrics(),
        "ml": {
            "prediction_count": 0,
            "drift_score": 0.0,
            "confidence_score": 0.0,
            "rolling_accuracy": 0.0,
        },
        "business": {
            "prediction_success_rate": 1.0,
            "failed_requests": 0,
            "suspicious_inputs": 0,
        },
    }

    logs_dir = project_root() / config["paths"]["logs_dir"]
    json_path = logs_dir / "metrics_snapshot.json"
    csv_path = logs_dir / "metrics_snapshot.csv"

    persist_metrics_json(json_path, payload)
    persist_metrics_csv(csv_path, payload)
    payload["paths"] = {"json": str(json_path), "csv": str(csv_path)}

    logger.info("Metrics snapshot captured", extra={"service": "metrics_service"})
    return payload


if __name__ == "__main__":
    run_metrics_snapshot()
