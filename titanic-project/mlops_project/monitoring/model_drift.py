"""Model drift monitoring.

Concept drift happens when the relationship between features and the target
changes. We simulate it by tracking prediction confidence and rolling accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px

from src.utils import load_config, project_root, save_json
from utils.logger import get_logger


def _load_prediction_log(config: Dict) -> pd.DataFrame:
    root = project_root()
    monitoring_dir = root / config["paths"]["monitoring_dir"]
    log_path = monitoring_dir / "prediction_log.csv"

    if log_path.exists():
        return pd.read_csv(log_path)

    # Create a synthetic log to demonstrate concept drift monitoring.
    rng = np.random.default_rng(42)
    size = 500
    data = {
        "prediction": rng.integers(0, 2, size=size),
        "confidence": rng.uniform(0.4, 0.95, size=size),
        "actual": rng.integers(0, 2, size=size),
    }
    df = pd.DataFrame(data)
    df.to_csv(log_path, index=False)
    return df


def run_model_drift() -> Dict:
    config = load_config()
    logger = get_logger("model_drift_service", "drift_log")

    df = _load_prediction_log(config)
    window = config["monitoring"]["model_drift"]["trend_window"]

    df["correct"] = df["prediction"] == df["actual"]
    df["rolling_accuracy"] = df["correct"].rolling(window).mean()
    df["rolling_confidence"] = df["confidence"].rolling(window).mean()

    latest_accuracy = float(df["rolling_accuracy"].dropna().iloc[-1]) if df["rolling_accuracy"].notna().any() else 1.0
    latest_confidence = float(df["rolling_confidence"].dropna().iloc[-1]) if df["rolling_confidence"].notna().any() else 1.0

    reports_dir = project_root() / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    trend_path = reports_dir / "model_drift_trend.html"
    trend_df = df[["rolling_accuracy", "rolling_confidence"]].dropna().reset_index()
    if not trend_df.empty:
        fig = px.line(trend_df, x="index", y=["rolling_accuracy", "rolling_confidence"], title="Model Drift Trends")
        fig.write_html(trend_path)

    summary_path = reports_dir / "model_drift_summary.json"
    summary = {
        "latest_accuracy": latest_accuracy,
        "latest_confidence": latest_confidence,
        "accuracy_threshold": config["monitoring"]["model_drift"]["accuracy_threshold"],
        "confidence_drop_threshold": config["monitoring"]["model_drift"]["confidence_drop_threshold"],
        "summary_path": str(summary_path),
        "trend_report": str(trend_path) if trend_df is not None else None,
    }
    save_json(summary_path, summary)

    logger.info(
        "Model drift analysis completed",
        extra={"service": "model_drift_service", "accuracy": latest_accuracy, "confidence": latest_confidence},
    )

    return summary


if __name__ == "__main__":
    run_model_drift()
