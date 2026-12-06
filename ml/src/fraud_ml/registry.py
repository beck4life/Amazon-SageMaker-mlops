"""Local versioned Model Registry with atomic champion pointer.

Mirrors Amazon SageMaker Model Registry semantics (versioned model packages + champion pointer)
so the serving layer can hot-swap models without redeploying the application.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib


def _next_version(versions_dir: Path) -> str:
    if not versions_dir.exists():
        return "v1"
    existing: list[int] = []
    for child in versions_dir.iterdir():
        if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
            existing.append(int(child.name[1:]))
    return f"v{max(existing, default=0) + 1}"


def promote_model(
    registry_dir: Path,
    pipeline: Any,
    model_name: str,
    dataset_version: str,
    metrics: dict[str, float],
    reference_stats: dict[str, list[float]],
) -> dict[str, Any]:
    """Save a new versioned model artifact and atomically update champion.json."""
    versions_dir = registry_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    version = _next_version(versions_dir)
    version_dir = versions_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    model_path = version_dir / "model.joblib"
    joblib.dump(pipeline, model_path)

    metadata: dict[str, Any] = {
        "model_version": version,
        "model_name": model_name,
        "dataset_version": dataset_version,
        "metrics": metrics,
        "reference_stats": reference_stats,
        "model_path": str(model_path.resolve()),
        "promoted_at": datetime.now(UTC).isoformat(),
    }

    metadata_path = version_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    champion_tmp = registry_dir / "champion.json.tmp"
    champion_path = registry_dir / "champion.json"
    champion_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(champion_tmp, champion_path)

    return metadata


def load_champion_metadata(registry_dir: Path) -> dict[str, Any]:
    """Load the active champion metadata from the registry."""
    champion_path = registry_dir / "champion.json"
    if not champion_path.exists():
        raise FileNotFoundError(
            f"No champion model found at {champion_path}. Run training first."
        )
    return json.loads(champion_path.read_text(encoding="utf-8"))
