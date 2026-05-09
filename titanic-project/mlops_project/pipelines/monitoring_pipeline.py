"""Monitoring pipeline that simulates a daily production job."""

from __future__ import annotations

from pathlib import Path

from monitoring.alerting import build_alerts, dispatch_alerts
from monitoring.data_drift import run_data_drift
from monitoring.model_drift import run_model_drift
from monitoring.metrics_tracker import run_metrics_snapshot
from utils.logger import get_logger
from utils.s3_utils import S3Client


def run_monitoring_pipeline() -> None:
    logger = get_logger("monitoring_pipeline", "metrics_log")
    logger.info("Monitoring pipeline started", extra={"service": "monitoring_pipeline"})

    drift_summary = run_data_drift()
    model_summary = run_model_drift()
    metrics = run_metrics_snapshot()

    alerts = build_alerts(drift_summary, model_summary)
    if alerts:
        dispatch_alerts(alerts)

    s3 = S3Client()
    if drift_summary.get("summary_path"):
        s3.upload_file(Path(drift_summary["summary_path"]), "drift_reports/data_drift_summary.json")
    if model_summary.get("summary_path"):
        s3.upload_file(Path(model_summary["summary_path"]), "drift_reports/model_drift_summary.json")
    if metrics.get("paths", {}).get("json"):
        s3.upload_file(Path(metrics["paths"]["json"]), "metrics/metrics_snapshot.json")

    logger.info("Monitoring pipeline completed", extra={"service": "monitoring_pipeline"})


if __name__ == "__main__":
    run_monitoring_pipeline()
