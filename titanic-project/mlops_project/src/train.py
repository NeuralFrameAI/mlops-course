"""Training pipeline with model and data versioning."""

from __future__ import annotations

from pathlib import Path
import os

import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.evaluate import compute_metrics, save_metrics
from src.features import get_feature_builder
from src.utils import (
    ensure_dirs,
    load_config,
    log_experiment,
    log_model_metadata,
    project_root,
    utc_timestamp,
    find_latest_file,
    save_json,
)


def build_model(config):
    # Configure the model based on the config type
    model_type = config["model"]["type"]
    params = config["model"]["params"]
    if model_type == "logistic_regression":
        return LogisticRegression(**params)
    return RandomForestClassifier(**params)


def setup_mlflow(config) -> None:
    # Configure MLflow tracking for the training run
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    experiment_name = config["mlflow"]["experiment_name"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def run() -> Path:
    # Execute the training pipeline end to end
    config = load_config()
    root = project_root()

    processed_dir = root / config["paths"]["processed_dir"]
    models_dir = root / config["paths"]["models_dir"]
    logs_dir = root / config["paths"]["logs_dir"]

    ensure_dirs([processed_dir, models_dir, logs_dir])

    processed_path = find_latest_file(processed_dir, "processed_*.csv")
    if processed_path is None:
        raise FileNotFoundError("No processed data found. Run src.data_pipeline first.")

    df = pd.read_csv(processed_path)

    builder = get_feature_builder(config["training"]["feature_strategy"])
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

    steps = []
    if config["training"]["scale_features"]:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", build_model(config)))

    model_version = utc_timestamp()

    setup_mlflow(config)
    run_name = f"{config['mlflow']['run_name_prefix']}_{model_version}"

    pipeline = Pipeline(steps)
    with mlflow.start_run(run_name=run_name):
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_test)
        metrics = compute_metrics(y_test, preds)

        model_path = models_dir / f"model_{model_version}.joblib"
        joblib.dump(pipeline, model_path)

        mlflow.log_params(
            {
                "model_type": config["model"]["type"],
                "feature_strategy": config["training"]["feature_strategy"],
                "test_size": config["training"]["test_size"],
                "scale_features": config["training"]["scale_features"],
                "data_version": processed_path.name,
            }
        )
        mlflow.log_params(config["model"]["params"])
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "data_version": processed_path.name,
                "feature_strategy": config["training"]["feature_strategy"],
            }
        )

        feature_columns_path = models_dir / f"feature_columns_{model_version}.json"
        save_json(feature_columns_path, {"columns": list(X.columns)})

        metrics_path = save_metrics(metrics, logs_dir)

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(feature_columns_path)
        mlflow.log_artifact(metrics_path)

        metadata = {
            "timestamp": model_version,
            "model_path": str(model_path),
            "feature_columns_path": str(feature_columns_path),
            "metrics_path": str(metrics_path),
            "metrics": metrics,
            "params": config["model"]["params"],
            "data_version": processed_path.name,
            "feature_strategy": config["training"]["feature_strategy"],
        }

        model_metadata_path = root / config["logging"]["model_metadata_file"]
        experiments_path = root / config["logging"]["experiments_file"]

        log_model_metadata(model_metadata_path, metadata)
        log_experiment(experiments_path, metadata)

    return model_path


if __name__ == "__main__":
    run()
