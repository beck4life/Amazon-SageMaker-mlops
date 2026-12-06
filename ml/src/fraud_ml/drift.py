"""PSI-based Data Drift Monitor comparing production traffic against champion reference stats."""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_ml.config import DEFAULT_REGISTRY_DIR, NUMERIC_FEATURES
from fraud_ml.registry import load_champion_metadata


@dataclass(frozen=True)
class DriftReport:
    model_version: str
    drift_detected: bool
    retrain_recommended: bool
    max_psi: float
    feature_psi: dict[str, float]


def _calculate_psi(reference_edges: list[float], actual_values: np.ndarray) -> float:
    """Compute Population Stability Index using reference decile bin edges."""
    edges = np.unique(np.asarray(reference_edges, dtype=float))
    if len(edges) < 3 or len(actual_values) == 0:
        return 0.0

    bins = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    n_bins = len(bins) - 1
    expected_pct = np.full(n_bins, 1.0 / n_bins, dtype=float)

    counts, _ = np.histogram(actual_values, bins=bins)
    actual_pct = counts / max(len(actual_values), 1)

    eps = 1e-4
    expected_safe = np.clip(expected_pct, eps, 1.0)
    actual_safe = np.clip(actual_pct, eps, 1.0)

    psi = float(np.sum((actual_safe - expected_safe) * np.log(actual_safe / expected_safe)))
    return round(max(psi, 0.0), 4)


def evaluate_drift(
    registry_dir: Path = DEFAULT_REGISTRY_DIR,
    current_df: pd.DataFrame | None = None,
    db_path: Path | None = None,
    psi_threshold: float = 0.20,
) -> DriftReport:
    """Evaluate feature drift against the active champion's reference distribution."""
    champion = load_champion_metadata(registry_dir)
    ref_stats: dict[str, list[float]] = champion.get("reference_stats", {})

    if current_df is None:
        if db_path is None or not db_path.exists():
            raise ValueError("Provide either current_df or an existing predictions db_path.")
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute("SELECT features_json FROM prediction_logs").fetchall()
        if not rows:
            raise ValueError("No logged predictions found in prediction_logs.")
        current_df = pd.DataFrame([json.loads(r[0]) for r in rows])

    feature_psi: dict[str, float] = {}
    for col in NUMERIC_FEATURES:
        if col in ref_stats and col in current_df.columns:
            values = current_df[col].to_numpy(dtype=float)
            feature_psi[col] = _calculate_psi(ref_stats[col], values)

    max_psi = max(feature_psi.values(), default=0.0)
    drift_detected = max_psi >= psi_threshold

    return DriftReport(
        model_version=str(champion["model_version"]),
        drift_detected=drift_detected,
        retrain_recommended=drift_detected,
        max_psi=max_psi,
        feature_psi=feature_psi,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check data drift against champion model.")
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--db-path", type=Path, default=Path("artifacts/predictions.db"))
    parser.add_argument("--psi-threshold", type=float, default=0.20)
    args = parser.parse_args()

    report = evaluate_drift(
        registry_dir=args.registry_dir,
        db_path=args.db_path,
        psi_threshold=args.psi_threshold,
    )
    print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()
