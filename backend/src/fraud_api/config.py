"""Backend configuration via environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    predictor_backend: Literal["local", "sagemaker"] = "local"
    registry_dir: Path = Path("artifacts/registry")
    db_path: Path = Path("artifacts/predictions.db")
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Amazon SageMaker Real-Time Endpoint settings (used when predictor_backend == "sagemaker")
    aws_region: str = "us-east-1"
    sagemaker_endpoint_name: str = ""
    sagemaker_target_variant: str = ""
    sagemaker_model_version_label: str = "sagemaker-endpoint"
