"""Training pipeline wrapper with registry and S3 publishing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from src.train import run as train_run
from src.utils import load_config, project_root, save_json, load_json
from utils.logger import get_logger
from utils.s3_utils import S3Client


def _update_registry(model_path: Path, metadata: Dict) -> None:
    config = load_config()
    registry_path = project_root() / config["model_registry"]["registry_file"]

    if registry_path.exists():
        registry = load_json(registry_path)
    else:
        registry = {"models": [], "latest": None}

    version = f"v{len(registry['models']) + 1}"
    entry = {
        "version": version,
        "model_path": str(model_path),
        "metrics": metadata.get("metrics", {}),
        "data_version": metadata.get("data_version"),
        "timestamp": metadata.get("timestamp"),
    }

    registry["models"].append(entry)
    registry["latest"] = version
    save_json(registry_path, registry)


def run_training_pipeline() -> Path:
    logger = get_logger("training_service", "training_log")
    logger.info("Starting training pipeline", extra={"service": "training_service"})

    model_path = train_run()

    config = load_config()
    model_metadata_file = project_root() / config["logging"]["model_metadata_file"]
    metadata_list = load_json(model_metadata_file)
    latest_metadata = metadata_list[-1] if metadata_list else {}

    _update_registry(model_path, latest_metadata)

    s3 = S3Client()
    registry_version = f"v{len(metadata_list)}"
    s3.upload_file(model_path, f"models/{registry_version}/model.joblib")

    logger.info(
        "Training pipeline completed",
        extra={"service": "training_service", "model_path": str(model_path)},
    )
    return model_path


if __name__ == "__main__":
    run_training_pipeline()
