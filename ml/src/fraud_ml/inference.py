"""Amazon SageMaker Inference Toolkit handler (model_fn / input_fn / predict_fn / output_fn)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def _find_model_file(base_dir: Path) -> Path:
    direct = base_dir / "model.joblib"
    if direct.exists():
        return direct
    matches = sorted(base_dir.rglob("model.joblib"))
    if not matches:
        raise FileNotFoundError(f"Could not locate model.joblib inside {base_dir}")
    return matches[0]


def model_fn(model_dir: str) -> dict[str, Any]:
    """Load the serialized sklearn Pipeline and metadata from SageMaker's /opt/ml/model."""
    base_dir = Path(model_dir)
    model_path = _find_model_file(base_dir)
    pipeline = joblib.load(model_path)

    metadata_path = model_path.parent / "metadata.json"
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        model_version = str(meta.get("model_version", "sagemaker-model"))
    else:
        model_version = os.getenv("SAGEMAKER_MODEL_VERSION", "sagemaker-model")

    return {"pipeline": pipeline, "model_version": model_version}


def input_fn(
    request_body: str | bytes,
    request_content_type: str = "application/json",
) -> pd.DataFrame:
    """Deserialize incoming SageMaker Runtime JSON payload into a DataFrame."""
    if not request_content_type.startswith("application/json"):
        raise ValueError(f"Unsupported content type: {request_content_type}")

    raw_text = request_body.decode("utf-8") if isinstance(request_body, bytes) else request_body
    payload = json.loads(raw_text)

    if isinstance(payload, dict):
        records = payload.get("instances") or payload.get("data")
    elif isinstance(payload, list):
        records = payload
    else:
        records = None

    if not isinstance(records, list) or not records:
        raise ValueError("Payload must contain a non-empty 'instances' or 'data' list.")

    return pd.DataFrame(records)


def predict_fn(input_data: pd.DataFrame, model: dict[str, Any]) -> dict[str, Any]:
    """Run fraud probability inference using the loaded sklearn Pipeline."""
    pipeline = model["pipeline"]
    probs = [round(float(p), 6) for p in pipeline.predict_proba(input_data)[:, 1]]
    return {
        "predictions": probs,
        "model_version": str(model.get("model_version", "sagemaker-model")),
    }


def output_fn(
    prediction: dict[str, Any],
    response_content_type: str = "application/json",
) -> tuple[str, str]:
    """Serialize prediction dictionary as JSON for SageMaker Runtime response."""
    if response_content_type not in {"application/json", "*/*"}:
        raise ValueError(f"Unsupported accept type: {response_content_type}")
    return json.dumps(prediction), "application/json"
