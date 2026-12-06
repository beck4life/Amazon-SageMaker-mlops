"""Training, candidate selection, quality gate, and champion promotion for Amazon SageMaker."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_ml.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_MIN_PR_AUC,
    DEFAULT_REGISTRY_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from fraud_ml.data_generator import DatasetVersion, generate_fraud_dataset
from fraud_ml.registry import promote_model
from fraud_ml.validation import validate_fraud_dataframe


class QualityGateError(RuntimeError):
    """Raised when the best candidate model does not pass the quality gate."""


@dataclass(frozen=True)
class TrainingResult:
    promoted: bool
    model_version: str
    model_name: str
    dataset_version: str
    metrics: dict[str, float]
    model_path: str


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def _compute_reference_stats(df: pd.DataFrame) -> dict[str, list[float]]:
    """Compute quantile bin edges per numeric feature for PSI drift detection."""
    stats: dict[str, list[float]] = {}
    quantiles = np.linspace(0.0, 1.0, 11)
    for col in NUMERIC_FEATURES:
        edges = np.quantile(df[col].to_numpy(dtype=float), quantiles).tolist()
        stats[col] = [float(x) for x in edges]
    return stats


def _evaluate_model(
    pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    probs = pipeline.predict_proba(x_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
    }


def _log_to_mlflow_if_available(
    dataset_version: str,
    model_name: str,
    metrics: dict[str, float],
) -> None:
    """Log params and metrics to SageMaker Managed MLflow when available."""
    try:
        import mlflow
    except ImportError:
        return

    try:
        mlflow.log_params({"dataset_version": dataset_version, "model_name": model_name})
        mlflow.log_metrics(metrics)
    except Exception:
        # Local runs without an active MLflow tracking URI should not fail training
        return


def _write_sagemaker_evaluation_report(
    output_dir: Path,
    model_version: str,
    model_name: str,
    dataset_version: str,
    metrics: dict[str, float],
) -> Path:
    """Write evaluation.json compatible with SageMaker Pipelines PropertyFile / ConditionStep."""
    report = {
        "model_version": model_version,
        "model_name": model_name,
        "dataset_version": dataset_version,
        "classification_metrics": {
            key: {"value": value} for key, value in metrics.items()
        },
    }
    eval_path = output_dir / "evaluation.json"
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return eval_path


def run_training_pipeline(
    registry_dir: Path = DEFAULT_REGISTRY_DIR,
    dataset_version: DatasetVersion = "v1",
    n_samples: int = 3000,
    min_pr_auc: float = DEFAULT_MIN_PR_AUC,
    seed: int = 42,
    output_model_dir: Path | None = None,
) -> TrainingResult:
    """Run validation -> candidate training -> quality gate -> registry promotion."""
    df = generate_fraud_dataset(
        n_samples=n_samples,
        dataset_version=dataset_version,
        seed=seed,
    )
    validate_fraud_dataframe(df)

    x = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=seed
    )

    candidates: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.08, max_iter=120, random_state=seed
        ),
    }

    best_name = ""
    best_pipeline: Pipeline | None = None
    best_metrics: dict[str, float] = {"pr_auc": -1.0}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(x_train, y_train)
        metrics = _evaluate_model(pipe, x_test, y_test)
        if metrics["pr_auc"] > best_metrics["pr_auc"]:
            best_name = name
            best_pipeline = pipe
            best_metrics = metrics

    _log_to_mlflow_if_available(
        dataset_version=dataset_version,
        model_name=best_name,
        metrics=best_metrics,
    )

    if best_pipeline is None or best_metrics["pr_auc"] < min_pr_auc:
        raise QualityGateError(
            f"Quality gate failed: best PR-AUC={best_metrics['pr_auc']:.4f} < {min_pr_auc:.4f}"
        )

    reference_stats = _compute_reference_stats(x_train)
    metadata = promote_model(
        registry_dir=registry_dir,
        pipeline=best_pipeline,
        model_name=best_name,
        dataset_version=dataset_version,
        metrics=best_metrics,
        reference_stats=reference_stats,
    )

    resolved_model_dir = output_model_dir
    if resolved_model_dir is None and os.getenv("SM_MODEL_DIR"):
        resolved_model_dir = Path(os.environ["SM_MODEL_DIR"])

    if resolved_model_dir is not None:
        resolved_model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metadata["model_path"], resolved_model_dir / "model.joblib")
        (resolved_model_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        _write_sagemaker_evaluation_report(
            output_dir=resolved_model_dir,
            model_version=metadata["model_version"],
            model_name=best_name,
            dataset_version=dataset_version,
            metrics=best_metrics,
        )

    return TrainingResult(
        promoted=True,
        model_version=metadata["model_version"],
        model_name=best_name,
        dataset_version=dataset_version,
        metrics=best_metrics,
        model_path=metadata["model_path"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and promote Fraud Detection model.")
    parser.add_argument("--dataset-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--min-pr-auc", type=float, default=DEFAULT_MIN_PR_AUC)
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument(
        "--output-model-dir",
        type=Path,
        default=None,
        help="Optional output directory for SageMaker Training Job (defaults to SM_MODEL_DIR).",
    )
    args = parser.parse_args()

    result = run_training_pipeline(
        registry_dir=args.registry_dir,
        dataset_version=args.dataset_version,
        n_samples=args.n_samples,
        min_pr_auc=args.min_pr_auc,
        output_model_dir=args.output_model_dir,
    )
    print(
        f"Promoted {result.model_version} ({result.model_name}, dataset={result.dataset_version}) "
        f"PR-AUC={result.metrics['pr_auc']} ROC-AUC={result.metrics['roc_auc']}"
    )


if __name__ == "__main__":
    main()
