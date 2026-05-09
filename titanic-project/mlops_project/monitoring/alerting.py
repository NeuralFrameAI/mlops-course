"""Alerting utilities for drift and operational incidents."""

from __future__ import annotations

from typing import Dict, List

from utils.logger import get_logger


def build_alerts(drift_summary: Dict, model_summary: Dict) -> List[str]:
    alerts = []
    if drift_summary.get("overall_drift_score", 0) >= 0.6:
        alerts.append("[ALERT] Data drift detected above threshold.")
    if model_summary.get("latest_accuracy", 1.0) < model_summary.get("accuracy_threshold", 0.75):
        alerts.append("[ALERT] Model accuracy below threshold.")
    return alerts


def dispatch_alerts(alerts: List[str]) -> None:
    logger = get_logger("alert_service", "drift_log")
    for message in alerts:
        logger.warning(message, extra={"service": "alert_service"})
