"""S3 helpers for artifact storage and retrieval.

Real ML platforms rely on object stores for durability, sharing, and lineage.
This module keeps S3 interactions centralized and versioned.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import boto3

from src.utils import load_config, project_root
from utils.logger import get_logger


@dataclass
class S3Location:
    bucket: str
    prefix: str


class S3Client:
    """Thin wrapper around boto3 for versioned artifacts."""

    def __init__(self) -> None:
        config = load_config()
        aws = config["aws"]
        self.bucket = aws["bucket_name"]
        self.base_prefix = aws["base_prefix"].strip("/")
        self.client = boto3.client("s3", region_name=aws["region"])
        self.logger = get_logger("s3_service", "s3_log")

    def _prefix(self, *parts: str) -> str:
        return "/".join([self.base_prefix, *[part.strip("/") for part in parts]])

    def upload_file(self, local_path: Path, s3_key: str) -> str:
        key = self._prefix(s3_key)
        self.client.upload_file(str(local_path), self.bucket, key)
        self.logger.info(
            "Uploaded artifact to S3",
            extra={"service": "s3_service", "bucket": self.bucket, "key": key},
        )
        return f"s3://{self.bucket}/{key}"

    def upload_metrics(self, local_path: Path) -> str:
        return self.upload_file(local_path, "metrics/latest_metrics.json")

    def get_latest_version(self) -> Optional[str]:
        prefix = self._prefix("models/")
        response = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix, Delimiter="/")
        candidates = []
        for entry in response.get("CommonPrefixes", []):
            name = entry["Prefix"].rstrip("/").split("/")[-1]
            if name.startswith("v") and name[1:].isdigit():
                candidates.append(name)
        if not candidates:
            return None
        return sorted(candidates, key=lambda v: int(v[1:]))[-1]

    def download_latest_model(self, destination: Path) -> Optional[Path]:
        latest = self.get_latest_version()
        if not latest:
            return None
        key = self._prefix("models", latest, "model.joblib")
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(destination))
        self.logger.info(
            "Downloaded latest model from S3",
            extra={"service": "s3_service", "bucket": self.bucket, "key": key},
        )
        return destination
