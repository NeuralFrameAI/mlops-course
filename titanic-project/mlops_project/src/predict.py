"""Batch prediction utilities for inference."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd

from src.features import get_feature_builder
from src.utils import load_config, latest_model_metadata, project_root, load_json


def align_features(df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    # Align inference features to the training feature set
    data = df.copy()
    for col in feature_columns:
        if col not in data.columns:
            data[col] = 0
    extra_cols = [col for col in data.columns if col not in feature_columns]
    data = data.drop(columns=extra_cols)
    return data[feature_columns]


def load_feature_columns(path: Path) -> List[str]:
    # Load feature column list from disk
    if not path.exists():
        raise FileNotFoundError(f"Feature columns file not found: {path}")

    content = load_json(path)
    if isinstance(content, dict) and "columns" in content:
        return content["columns"]
    if isinstance(content, list) and content and isinstance(content[0], str):
        return content
    raise ValueError("Invalid feature columns file format.")


def predict_batch(payload: List[Dict]) -> Dict[str, List[int]]:
    # Run predictions on a list of passenger records
    config = load_config()
    root = project_root()
    logs_dir = root / config["paths"]["logs_dir"]

    metadata = latest_model_metadata(logs_dir / "model_metadata.json")
    if not metadata:
        raise FileNotFoundError("No model metadata found. Train a model first.")

    model_path = Path(metadata["model_path"])
    feature_columns_path = Path(metadata["feature_columns_path"])

    model = joblib.load(model_path)

    df = pd.DataFrame(payload)
    builder = get_feature_builder(metadata["feature_strategy"])
    featured = builder(df)

    X = featured.drop(columns=[config["training"]["target_column"], "PassengerId"], errors="ignore")
    feature_columns = load_feature_columns(feature_columns_path)
    X_aligned = align_features(X, feature_columns)

    predictions = model.predict(X_aligned)
    return {
        "model_version": model_path.name,
        "predictions": [int(value) for value in predictions],
    }
