"""Data drift detection pipeline.

In production, data drift means the statistical properties of incoming data
no longer match the data the model was trained on. This module simulates the
checks real teams run daily to catch silent failures early.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import plotly.express as px

from src.utils import load_config, project_root, save_json
from utils.drift_utils import (
    compute_psi,
    ks_test,
    mean_std_diff,
    plot_feature_histogram,
)
from utils.logger import get_logger


def _load_reference_dataset(config: Dict) -> pd.DataFrame:
    """Load or bootstrap the reference dataset used as the baseline."""

    root = project_root()
    reference_dir = root / config["paths"]["drift_reference_dir"]
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_path = reference_dir / "reference.csv"

    if reference_path.exists():
        return pd.read_csv(reference_path)

    processed_dir = root / config["paths"]["processed_dir"]
    latest = sorted(processed_dir.glob("processed_*.csv"))
    if not latest:
        raise FileNotFoundError("No processed data found for drift reference.")

    reference_df = pd.read_csv(latest[-1])
    reference_df.to_csv(reference_path, index=False)
    return reference_df


def _load_production_dataset(config: Dict) -> pd.DataFrame:
    """Load the latest production-like dataset for drift comparison."""

    root = project_root()
    monitoring_dir = root / config["paths"]["monitoring_dir"]
    monitoring_dir.mkdir(parents=True, exist_ok=True)
    production_path = monitoring_dir / "production_snapshot.csv"

    if production_path.exists():
        return pd.read_csv(production_path)

    processed_dir = root / config["paths"]["processed_dir"]
    latest = sorted(processed_dir.glob("processed_*.csv"))
    if not latest:
        raise FileNotFoundError("No processed data found for production snapshot.")

    production_df = pd.read_csv(latest[-1]).sample(frac=0.5, random_state=42)
    production_df.to_csv(production_path, index=False)
    return production_df


def _split_feature_types(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    numeric = df.select_dtypes(include=["number"]).copy()
    categorical = df.select_dtypes(include=["object", "category"]).copy()
    return numeric, categorical


def run_data_drift() -> Dict:
    """Run drift checks and persist summary artifacts."""

    config = load_config()
    logger = get_logger("drift_service", "drift_log")

    reference = _load_reference_dataset(config)
    production = _load_production_dataset(config)

    numeric_ref, cat_ref = _split_feature_types(reference)
    numeric_prod, cat_prod = _split_feature_types(production)

    psi_scores = {}
    ks_scores = {}
    mean_std_scores = {}

    for column in numeric_ref.columns:
        psi_scores[column] = compute_psi(numeric_ref[column], numeric_prod[column])
        ks_scores[column] = ks_test(numeric_ref[column], numeric_prod[column])
        mean_std_scores[column] = mean_std_diff(numeric_ref[column], numeric_prod[column])

    cat_drift = {}
    for column in cat_ref.columns:
        ref_dist = cat_ref[column].value_counts(normalize=True)
        prod_dist = cat_prod[column].value_counts(normalize=True)
        combined = ref_dist.to_frame("ref").join(prod_dist.to_frame("prod"), how="outer").fillna(0)
        cat_drift[column] = float((combined["ref"] - combined["prod"]).abs().sum())

    drift_scores = [*psi_scores.values(), *mean_std_scores.values(), *cat_drift.values()]
    overall_score = float(sum(drift_scores) / max(len(drift_scores), 1))

    reports_dir = project_root() / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    for column in numeric_ref.columns:
        plot_feature_histogram(
            numeric_ref[column],
            numeric_prod[column],
            reports_dir / f"hist_{column}.png",
            title=f"{column} drift comparison",
        )

    if psi_scores:
        psi_df = pd.DataFrame({"feature": list(psi_scores.keys()), "psi": list(psi_scores.values())})
        heatmap = px.imshow(
            psi_df.set_index("feature").T,
            aspect="auto",
            title="PSI Drift Heatmap",
        )
        heatmap.write_html(reports_dir / "psi_heatmap.html")

    html_report_path = reports_dir / "evidently_data_drift.html"
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=production)
        report.save_html(str(html_report_path))
    except Exception:
        html_report_path = None

    summary_path = reports_dir / "data_drift_summary.json"
    summary = {
        "overall_drift_score": overall_score,
        "psi": psi_scores,
        "ks_pvalues": ks_scores,
        "mean_std": mean_std_scores,
        "categorical_drift": cat_drift,
        "summary_path": str(summary_path),
        "evidently_report": str(html_report_path) if html_report_path else None,
    }
    save_json(summary_path, summary)

    logger.info(
        "Data drift analysis completed",
        extra={"service": "drift_service", "drift_score": overall_score},
    )

    return summary


if __name__ == "__main__":
    run_data_drift()
