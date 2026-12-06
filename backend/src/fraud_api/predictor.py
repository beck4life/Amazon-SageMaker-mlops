"""Inference adapter seam: LocalArtifactPredictor (free local) and SageMakerPredictor (AWS)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import pandas as pd


@dataclass(frozen=True)
class ModelMetadata:
    model_version: str
    model_name: str
    dataset_version: str
    predictor_backend: str
    metrics: dict[str, float]
    promoted_at: str


class PredictorAdapter(Protocol):
    """Stable inference boundary decoupling the FastAPI app from model deployment."""

    @property
    def backend_name(self) -> str: ...

    @property
    def is_loaded(self) -> bool: ...

    def metadata(self) -> ModelMetadata: ...

    def predict_proba(self, features: dict[str, Any]) -> float: ...

    def reload(self) -> ModelMetadata: ...


class LocalArtifactPredictor:
    """Loads the active champion model from the local versioned registry.

    Supports zero-downtime hot-reload when the MLOps pipeline promotes a new version.
    """

    def __init__(self, registry_dir: Path) -> None:
        self._registry_dir = registry_dir
        self._pipeline: Any = None
        self._meta: ModelMetadata | None = None
        if (self._registry_dir / "champion.json").exists():
            self.reload()

    @property
    def backend_name(self) -> str:
        return "local"

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None and self._meta is not None

    def reload(self) -> ModelMetadata:
        champion_path = self._registry_dir / "champion.json"
        if not champion_path.exists():
            raise FileNotFoundError(f"Champion metadata not found at {champion_path}")

        raw = json.loads(champion_path.read_text(encoding="utf-8"))
        model_path = Path(raw["model_path"])
        if not model_path.exists():
            model_path = self._registry_dir / "versions" / raw["model_version"] / "model.joblib"

        self._pipeline = joblib.load(model_path)
        self._meta = ModelMetadata(
            model_version=str(raw["model_version"]),
            model_name=str(raw["model_name"]),
            dataset_version=str(raw["dataset_version"]),
            predictor_backend=self.backend_name,
            metrics={k: float(v) for k, v in raw.get("metrics", {}).items()},
            promoted_at=str(raw.get("promoted_at", "")),
        )
        return self._meta

    def metadata(self) -> ModelMetadata:
        if self._meta is None:
            raise RuntimeError("No champion model loaded. Run training and reload.")
        return self._meta

    def predict_proba(self, features: dict[str, Any]) -> float:
        if self._pipeline is None:
            raise RuntimeError("No champion model loaded. Run training and reload.")
        frame = pd.DataFrame([features])
        prob = float(self._pipeline.predict_proba(frame)[0, 1])
        return max(0.0, min(1.0, prob))


class SageMakerPredictor:
    """Forwards prediction requests to a live Amazon SageMaker Real-Time Endpoint."""

    def __init__(
        self,
        endpoint_name: str,
        aws_region: str = "us-east-1",
        target_variant: str = "",
        version_label: str = "sagemaker-endpoint",
        runtime_client: Any = None,
    ) -> None:
        self._endpoint_name = endpoint_name.strip()
        self._aws_region = aws_region.strip() or "us-east-1"
        self._target_variant = target_variant.strip()
        self._default_version_label = version_label
        self._active_version = version_label
        self._invoked_variant = target_variant.strip()
        self._injected_client = runtime_client
        self._runtime_client = runtime_client

    def _get_client(self) -> Any:
        if self._runtime_client is not None:
            return self._runtime_client

        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required when PREDICTOR_BACKEND=sagemaker. "
                "Install it with: uv sync --extra aws"
            ) from exc

        self._runtime_client = boto3.client("sagemaker-runtime", region_name=self._aws_region)
        return self._runtime_client

    @property
    def backend_name(self) -> str:
        return "sagemaker"

    @property
    def is_loaded(self) -> bool:
        return bool(self._endpoint_name)

    def reload(self) -> ModelMetadata:
        if self._injected_client is None:
            self._runtime_client = None
        return self.metadata()

    def metadata(self) -> ModelMetadata:
        variant_suffix = f" ({self._invoked_variant})" if self._invoked_variant else ""
        return ModelMetadata(
            model_version=self._active_version,
            model_name=f"{self._endpoint_name}{variant_suffix}" or "sagemaker-endpoint",
            dataset_version="sagemaker-managed",
            predictor_backend=self.backend_name,
            metrics={},
            promoted_at="managed-by-sagemaker",
        )

    def predict_proba(self, features: dict[str, Any]) -> float:
        if not self.is_loaded:
            raise RuntimeError(
                "Amazon SageMaker endpoint is not configured. Set SAGEMAKER_ENDPOINT_NAME."
            )

        client = self._get_client()
        invoke_kwargs: dict[str, Any] = {
            "EndpointName": self._endpoint_name,
            "ContentType": "application/json",
            "Accept": "application/json",
            "Body": json.dumps({"instances": [features]}).encode("utf-8"),
        }
        if self._target_variant:
            invoke_kwargs["TargetVariant"] = self._target_variant

        response = client.invoke_endpoint(**invoke_kwargs)
        if response.get("InvokedProductionVariant"):
            self._invoked_variant = str(response["InvokedProductionVariant"])

        raw_stream = response["Body"]
        raw_bytes = raw_stream.read() if hasattr(raw_stream, "read") else raw_stream
        raw_text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else str(raw_bytes)
        raw_body: Any = json.loads(raw_text)

        if isinstance(raw_body, dict):
            if raw_body.get("model_version"):
                self._active_version = str(raw_body["model_version"])
            if "predictions" in raw_body and raw_body["predictions"]:
                first = raw_body["predictions"][0]
                prob = float(first[-1] if isinstance(first, list) else first)
            elif "fraud_probability" in raw_body:
                prob = float(raw_body["fraud_probability"])
            else:
                raise ValueError(f"Unexpected SageMaker response payload: {raw_body}")
        elif isinstance(raw_body, list) and raw_body:
            first = raw_body[0]
            prob = float(first[-1] if isinstance(first, list) else first)
        else:
            prob = float(raw_body)

        return max(0.0, min(1.0, prob))
