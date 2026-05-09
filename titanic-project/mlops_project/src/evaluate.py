"""Model evaluation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.features import get_feature_builder
from src.predict import align_features, load_feature_columns
from src.utils import (
    latest_model_metadata,
    load_config,
    project_root,
    save_json,
    utc_timestamp,
)


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    # Compute classification metrics for binary outcomes
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def save_metrics(metrics: Dict[str, float], logs_dir: Path) -> Path:
    # Save metrics to a versioned JSON file
    version = utc_timestamp()
    path = logs_dir / f"metrics_{version}.json"
    save_json(path, metrics)
    return path


def evaluate_latest() -> Dict[str, object]:
    # Evaluate the most recent trained model
    config = load_config()
    root = project_root()

    logs_dir = root / config["paths"]["logs_dir"]
    processed_dir = root / config["paths"]["processed_dir"]

    metadata = latest_model_metadata(root / config["logging"]["model_metadata_file"])
    if not metadata:
        raise FileNotFoundError("No model metadata found. Train a model first.")

    processed_path = processed_dir / metadata["data_version"]
    if not processed_path.exists():
        raise FileNotFoundError(f"Processed data not found: {processed_path}")

    df = pd.read_csv(processed_path)
    builder = get_feature_builder(metadata["feature_strategy"])
    featured = builder(df)

    target_col = config["training"]["target_column"]
    X = featured.drop(columns=[target_col, "PassengerId"], errors="ignore")
    y = featured[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["training"]["test_size"],
        random_state=config["project"]["seed"],
        stratify=y,
    )

    model_path = Path(metadata["model_path"])
    model = joblib.load(model_path)

    feature_columns = load_feature_columns(Path(metadata["feature_columns_path"]))
    X_test = align_features(X_test, feature_columns)

    preds = model.predict(X_test)
    metrics = compute_metrics(y_test, preds)
    metrics_path = save_metrics(metrics, logs_dir)

    return {
        "model_version": model_path.name,
        "metrics": metrics,
        "metrics_path": str(metrics_path),
    }


if __name__ == "__main__":
    # Placeholder entry for direct execution
    print("Use src.train to run evaluation in the training pipeline.")
