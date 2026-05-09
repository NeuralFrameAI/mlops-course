"""Prediction pipeline wrapper with structured logging."""

from __future__ import annotations

from typing import Dict, List

from src.predict import predict_batch
from utils.logger import get_logger


def run_prediction_pipeline(payload: List[Dict]) -> Dict:
    logger = get_logger("prediction_service", "prediction_log")
    logger.info("Running prediction batch", extra={"service": "prediction_service", "count": len(payload)})

    result = predict_batch(payload)

    logger.info(
        "Prediction batch completed",
        extra={"service": "prediction_service", "model_version": result.get("model_version")},
    )
    return result
