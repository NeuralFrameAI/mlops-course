"""Metrics utilities for tracking operational and ML metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.utils import project_root


def persist_metrics_json(path: Path, payload: Dict[str, Any]) -> Path:
    """Save metrics as JSON for easy ingestion by monitoring tools."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def persist_metrics_csv(path: Path, payload: Dict[str, Any]) -> Path:
    """Append metrics to a CSV file to enable time-series review."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([payload])
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)
    return path


def default_metrics_paths() -> Dict[str, Path]:
    root = project_root()
    return {
        "json": root / "logs" / "metrics.json",
        "csv": root / "logs" / "metrics.csv",
    }
