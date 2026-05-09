"""Utility helpers for config, logging, and versioning."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def project_root() -> Path:
    # Resolve the project root based on this file location
    return Path(__file__).resolve().parents[1]


def load_config() -> Dict[str, Any]:
    # Load the central YAML configuration
    config_path = project_root() / "config" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dirs(paths: List[Path]) -> None:
    # Ensure required directories exist for outputs
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def utc_timestamp() -> str:
    # Generate a stable timestamp for versioned artifacts
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def save_json(path: Path, payload: Any) -> None:
    # Persist JSON to disk in a readable format
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path: Path) -> Any:
    # Load JSON content from disk
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_json_list(path: Path) -> List[Dict[str, Any]]:
    # Read a JSON list if it exists, otherwise return empty list
    if not path.exists():
        return []
    data = load_json(path)
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected a list in {path}")


def append_json_list(path: Path, entry: Dict[str, Any]) -> None:
    # Append a dictionary entry to a JSON list on disk
    data = read_json_list(path)
    data.append(entry)
    save_json(path, data)


def find_latest_file(directory: Path, pattern: str) -> Optional[Path]:
    # Find the most recent file matching a pattern
    matches = list(directory.glob(pattern))
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def log_experiment(log_path: Path, entry: Dict[str, Any]) -> None:
    # Store a lightweight experiment record
    append_json_list(log_path, entry)


def log_data_version(log_path: Path, entry: Dict[str, Any]) -> None:
    # Track processed data versions for reproducibility
    append_json_list(log_path, entry)


def log_model_metadata(log_path: Path, entry: Dict[str, Any]) -> None:
    # Track model artifacts and their metadata
    append_json_list(log_path, entry)


def latest_model_metadata(log_path: Path) -> Optional[Dict[str, Any]]:
    # Load the most recent model metadata entry
    data = read_json_list(log_path)
    if not data:
        return None
    return data[-1]
