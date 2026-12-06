"""Integration tests at the ML pipeline and Amazon SageMaker artifacts seam."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fraud_ml.data_generator import generate_fraud_dataset
from fraud_ml.drift import evaluate_drift
from fraud_ml.inference import input_fn, model_fn, output_fn, predict_fn
from fraud_ml.registry import load_champion_metadata
from fraud_ml.sagemaker_pipeline import export_sagemaker_specs
from fraud_ml.train import QualityGateError, run_training_pipeline


def test_training_pipeline_promotes_v1_champion(tmp_path: Path) -> None:
    registry_dir = tmp_path / "registry"
    sm_model_dir = tmp_path / "sm_model"

    result = run_training_pipeline(
        registry_dir=registry_dir,
        dataset_version="v1",
        n_samples=1500,
        min_pr_auc=0.60,
        output_model_dir=sm_model_dir,
    )

    assert result.promoted is True
    assert result.model_version == "v1"
    assert result.metrics["pr_auc"] >= 0.60
    assert result.metrics["roc_auc"] >= 0.80
    assert Path(result.model_path).exists()

    # Verify SageMaker evaluation report and model artifacts
    eval_path = sm_model_dir / "evaluation.json"
    assert eval_path.exists()
    eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_doc["classification_metrics"]["pr_auc"]["value"] >= 0.60

    champion = load_champion_metadata(registry_dir)
    assert champion["model_version"] == "v1"
    assert champion["dataset_version"] == "v1"


def test_quality_gate_blocks_underperforming_model_without_overwriting_champion(
    tmp_path: Path,
) -> None:
    registry_dir = tmp_path / "registry"
    run_training_pipeline(
        registry_dir=registry_dir,
        dataset_version="v1",
        n_samples=1200,
        min_pr_auc=0.60,
    )

    with pytest.raises(QualityGateError, match="Quality gate failed"):
        run_training_pipeline(
            registry_dir=registry_dir,
            dataset_version="v2",
            n_samples=1200,
            min_pr_auc=0.9999,
        )

    champion = load_champion_metadata(registry_dir)
    assert champion["model_version"] == "v1"


def test_retraining_promotes_v2_over_v1(tmp_path: Path) -> None:
    registry_dir = tmp_path / "registry"

    v1 = run_training_pipeline(
        registry_dir=registry_dir,
        dataset_version="v1",
        n_samples=1200,
        min_pr_auc=0.60,
    )
    v2 = run_training_pipeline(
        registry_dir=registry_dir,
        dataset_version="v2",
        n_samples=1200,
        min_pr_auc=0.60,
    )

    assert v1.model_version == "v1"
    assert v2.model_version == "v2"
    champion = load_champion_metadata(registry_dir)
    assert champion["model_version"] == "v2"
    assert champion["dataset_version"] == "v2"


def test_drift_monitor_detects_shifted_production_traffic(tmp_path: Path) -> None:
    registry_dir = tmp_path / "registry"
    run_training_pipeline(
        registry_dir=registry_dir,
        dataset_version="v1",
        n_samples=1500,
        min_pr_auc=0.60,
    )

    same_dist = generate_fraud_dataset(n_samples=500, dataset_version="v1", seed=99)
    stable_report = evaluate_drift(registry_dir=registry_dir, current_df=same_dist)
    assert stable_report.drift_detected is False
    assert stable_report.retrain_recommended is False

    shifted_dist = generate_fraud_dataset(n_samples=500, dataset_version="v2", seed=123)
    shifted_dist["amount"] = shifted_dist["amount"] * 3.0
    shifted_dist["distance_from_home_km"] = shifted_dist["distance_from_home_km"] * 4.0
    drift_report = evaluate_drift(registry_dir=registry_dir, current_df=shifted_dist)
    assert drift_report.drift_detected is True
    assert drift_report.retrain_recommended is True
    assert drift_report.max_psi >= 0.20


def test_sagemaker_specs_export_valid_pipeline_and_endpoint_configs(tmp_path: Path) -> None:
    exported = export_sagemaker_specs(output_dir=tmp_path)

    expected_files = {
        "pipeline-definition.json",
        "endpoint-config-blue.json",
        "endpoint-config-canary.json",
        "requirements.txt",
    }
    assert expected_files.issubset({p.name for p in exported})

    pipeline_doc = json.loads((tmp_path / "pipeline-definition.json").read_text(encoding="utf-8"))
    assert pipeline_doc["Version"] == "2020-12-01"
    step_names = {step["Name"] for step in pipeline_doc["Steps"]}
    assert {"TrainFraudModel", "RegisterFraudModel"}.issubset(step_names)

    blue_doc = json.loads((tmp_path / "endpoint-config-blue.json").read_text(encoding="utf-8"))
    assert blue_doc["ProductionVariants"][0]["VariantName"] == "variant-v1"
    assert blue_doc["DataCaptureConfig"]["EnableCapture"] is True

    canary_doc = json.loads((tmp_path / "endpoint-config-canary.json").read_text(encoding="utf-8"))
    weights = {
        v["VariantName"]: v["InitialVariantWeight"] for v in canary_doc["ProductionVariants"]
    }
    assert weights == {"variant-v1": 0.8, "variant-v2": 0.2}


def test_sagemaker_inference_handler_scores_promoted_model(tmp_path: Path) -> None:
    registry_dir = tmp_path / "registry"
    result = run_training_pipeline(
        registry_dir=registry_dir,
        dataset_version="v1",
        n_samples=1200,
        min_pr_auc=0.60,
    )

    model_dir = str(Path(result.model_path).parent)
    loaded_model = model_fn(model_dir)

    payload = json.dumps(
        {
            "instances": [
                {
                    "amount": 45.5,
                    "hour_of_day": 14,
                    "distance_from_home_km": 2.5,
                    "tx_count_last_1h": 1,
                    "avg_amount_30d": 60.0,
                    "account_age_days": 1400,
                    "is_international": 0,
                    "card_present": 1,
                    "merchant_category": "groceries",
                    "channel": "pos",
                },
                {
                    "amount": 4800.0,
                    "hour_of_day": 3,
                    "distance_from_home_km": 320.0,
                    "tx_count_last_1h": 6,
                    "avg_amount_30d": 120.0,
                    "account_age_days": 25,
                    "is_international": 1,
                    "card_present": 0,
                    "merchant_category": "crypto_exchange",
                    "channel": "online",
                },
            ]
        }
    )

    frame = input_fn(payload, "application/json")
    raw_pred = predict_fn(frame, loaded_model)
    body, content_type = output_fn(raw_pred, "application/json")

    assert content_type == "application/json"
    response = json.loads(body)
    assert response["model_version"] == "v1"
    assert len(response["predictions"]) == 2
    assert 0.0 <= response["predictions"][0] <= 1.0
    assert 0.0 <= response["predictions"][1] <= 1.0
    assert response["predictions"][1] > response["predictions"][0]
