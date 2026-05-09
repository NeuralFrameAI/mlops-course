"""Data ingestion, validation, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from src.utils import ensure_dirs, load_config, log_data_version, project_root, utc_timestamp


REQUIRED_COLUMNS: List[str] = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]


def validate_schema(df: pd.DataFrame, required: List[str]) -> None:
    # Validate incoming data against a strict schema
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_fill_grouped(df: pd.DataFrame) -> pd.DataFrame:
    # Group-based imputation for missing values
    data = df.copy()
    data["Cabin"] = data["Cabin"].fillna("Unknown")
    data["Age"] = data.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda s: s.fillna(s.median())
    )
    data["Fare"] = data.groupby("Pclass")["Fare"].transform(
        lambda s: s.fillna(s.median())
    )
    data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])
    return data


def run() -> Path:
    # Execute the end-to-end data preparation flow
    config = load_config()
    root = project_root()

    raw_path = root / config["paths"]["raw_data"]
    processed_dir = root / config["paths"]["processed_dir"]
    logs_dir = root / config["paths"]["logs_dir"]

    ensure_dirs([processed_dir, logs_dir])

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found at {raw_path}")

    df = pd.read_csv(raw_path)
    validate_schema(df, REQUIRED_COLUMNS)

    cleaned = clean_fill_grouped(df)

    version = utc_timestamp()
    processed_path = processed_dir / f"processed_{version}.csv"
    cleaned.to_csv(processed_path, index=False)

    data_versions_path = root / config["logging"]["data_versions_file"]
    log_data_version(
        data_versions_path,
        {
            "timestamp": version,
            "processed_path": str(processed_path),
            "rows": int(cleaned.shape[0]),
            "cols": int(cleaned.shape[1]),
        },
    )

    return processed_path


if __name__ == "__main__":
    run()
