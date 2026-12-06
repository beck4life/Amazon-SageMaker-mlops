"""Amazon SageMaker Pipelines & Real-Time Endpoint spec generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _pipeline_definition() -> dict[str, Any]:
    """Generate a SageMaker Pipelines JSON definition (Version 2020-12-01)."""
    return {
        "Version": "2020-12-01",
        "Metadata": {
            "Description": (
                "End-to-end Amazon SageMaker Fraud Detection MLOps pipeline: "
                "Training -> PR-AUC Quality Gate -> SageMaker Model Registry."
            )
        },
        "Parameters": [
            {"Name": "DatasetVersion", "Type": "String", "DefaultValue": "v1"},
            {"Name": "NSamples", "Type": "Integer", "DefaultValue": 3000},
            {"Name": "MinPrAuc", "Type": "Float", "DefaultValue": 0.65},
            {
                "Name": "ModelPackageGroupName",
                "Type": "String",
                "DefaultValue": "fraud-detection-models",
            },
            {
                "Name": "ModelApprovalStatus",
                "Type": "String",
                "DefaultValue": "PendingManualApproval",
            },
            {
                "Name": "TrainingInstanceType",
                "Type": "String",
                "DefaultValue": "ml.m5.large",
            },
            {
                "Name": "TrainingImageUri",
                "Type": "String",
                "DefaultValue": (
                    "683313688378.dkr.ecr.us-east-1.amazonaws.com/"
                    "sagemaker-scikit-learn:1.2-1-cpu-py3"
                ),
            },
            {
                "Name": "RoleArn",
                "Type": "String",
                "DefaultValue": "arn:aws:iam::123456789012:role/SageMakerExecutionRole",
            },
            {
                "Name": "ArtifactBucket",
                "Type": "String",
                "DefaultValue": "s3://your-sagemaker-mlops-bucket/fraud-detection",
            },
        ],
        "PipelineExperimentConfig": {
            "ExperimentName": "fraud-detection-mlops",
            "TrialName": {"Get": "Execution.PipelineExecutionId"},
        },
        "Steps": [
            {
                "Name": "TrainFraudModel",
                "Type": "Training",
                "Arguments": {
                    "AlgorithmSpecification": {
                        "TrainingImage": {"Get": "Parameters.TrainingImageUri"},
                        "TrainingInputMode": "File",
                    },
                    "HyperParameters": {
                        "sagemaker_program": "train.py",
                        "dataset-version": {"Get": "Parameters.DatasetVersion"},
                        "n-samples": {"Std:Join": {"On": "", "Values": [
                            {"Get": "Parameters.NSamples"}
                        ]}},
                        "min-pr-auc": {"Std:Join": {"On": "", "Values": [
                            {"Get": "Parameters.MinPrAuc"}
                        ]}},
                    },
                    "OutputDataConfig": {
                        "S3OutputPath": {
                            "Std:Join": {
                                "On": "/",
                                "Values": [
                                    {"Get": "Parameters.ArtifactBucket"},
                                    "models",
                                ],
                            }
                        }
                    },
                    "ResourceConfig": {
                        "InstanceCount": 1,
                        "InstanceType": {"Get": "Parameters.TrainingInstanceType"},
                        "VolumeSizeInGB": 20,
                    },
                    "RoleArn": {"Get": "Parameters.RoleArn"},
                    "StoppingCondition": {"MaxRuntimeInSeconds": 3600},
                },
            },
            {
                "Name": "RegisterFraudModel",
                "Type": "RegisterModel",
                "DependsOn": ["TrainFraudModel"],
                "Arguments": {
                    "ModelPackageGroupName": {"Get": "Parameters.ModelPackageGroupName"},
                    "ModelApprovalStatus": {"Get": "Parameters.ModelApprovalStatus"},
                    "InferenceSpecification": {
                        "Containers": [
                            {
                                "Image": {"Get": "Parameters.TrainingImageUri"},
                                "ModelDataUrl": {
                                    "Get": "Steps.TrainFraudModel.ModelArtifacts.S3ModelArtifacts"
                                },
                                "Environment": {
                                    "SAGEMAKER_PROGRAM": "inference.py",
                                    "SAGEMAKER_MODEL_VERSION": {
                                        "Get": "Parameters.DatasetVersion"
                                    },
                                },
                            }
                        ],
                        "SupportedContentTypes": ["application/json"],
                        "SupportedResponseMIMETypes": ["application/json"],
                        "SupportedRealtimeInferenceInstanceTypes": [
                            "ml.t2.medium",
                            "ml.m5.large",
                        ],
                    },
                },
            },
        ],
    }


def _endpoint_config_blue() -> dict[str, Any]:
    """CreateEndpointConfig payload for initial v1 (100% traffic) with Data Capture enabled."""
    return {
        "EndpointConfigName": "fraud-detection-config-v1",
        "ProductionVariants": [
            {
                "VariantName": "variant-v1",
                "ModelName": "fraud-detector-v1",
                "InitialInstanceCount": 1,
                "InstanceType": "ml.m5.large",
                "InitialVariantWeight": 1.0,
            }
        ],
        "DataCaptureConfig": {
            "EnableCapture": True,
            "InitialSamplingPercentage": 100,
            "DestinationS3Uri": "s3://your-sagemaker-mlops-bucket/fraud-detection/data-capture",
            "CaptureOptions": [
                {"CaptureMode": "Input"},
                {"CaptureMode": "Output"},
            ],
            "CaptureContentTypeHeader": {
                "JsonContentTypes": ["application/json"],
            },
        },
    }


def _endpoint_config_canary() -> dict[str, Any]:
    """CreateEndpointConfig payload for Canary/Blue-Green rollout (v1 80% / v2 20%)."""
    return {
        "EndpointConfigName": "fraud-detection-config-v2-canary",
        "ProductionVariants": [
            {
                "VariantName": "variant-v1",
                "ModelName": "fraud-detector-v1",
                "InitialInstanceCount": 1,
                "InstanceType": "ml.m5.large",
                "InitialVariantWeight": 0.8,
            },
            {
                "VariantName": "variant-v2",
                "ModelName": "fraud-detector-v2",
                "InitialInstanceCount": 1,
                "InstanceType": "ml.m5.large",
                "InitialVariantWeight": 0.2,
            },
        ],
        "DataCaptureConfig": {
            "EnableCapture": True,
            "InitialSamplingPercentage": 100,
            "DestinationS3Uri": "s3://your-sagemaker-mlops-bucket/fraud-detection/data-capture",
            "CaptureOptions": [
                {"CaptureMode": "Input"},
                {"CaptureMode": "Output"},
            ],
            "CaptureContentTypeHeader": {
                "JsonContentTypes": ["application/json"],
            },
        },
    }


def _requirements_txt() -> str:
    return "\n".join(
        [
            "scikit-learn>=1.5.2",
            "pandas>=2.2.3",
            "numpy>=2.1.0",
            "joblib>=1.4.2",
        ]
    ) + "\n"


def export_sagemaker_specs(output_dir: Path = Path("sagemaker")) -> list[Path]:
    """Export Amazon SageMaker Pipelines and Endpoint Configuration manifests."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_specs: dict[str, dict[str, Any]] = {
        "pipeline-definition.json": _pipeline_definition(),
        "endpoint-config-blue.json": _endpoint_config_blue(),
        "endpoint-config-canary.json": _endpoint_config_canary(),
    }

    written: list[Path] = []
    for filename, doc in json_specs.items():
        path = output_dir / filename
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        written.append(path)

    req_path = output_dir / "requirements.txt"
    req_path.write_text(_requirements_txt(), encoding="utf-8")
    written.append(req_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Amazon SageMaker Pipelines and Endpoint Config specs."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("sagemaker"))
    args = parser.parse_args()
    files = export_sagemaker_specs(output_dir=args.output_dir)
    for path in files:
        print(f"Exported {path}")


if __name__ == "__main__":
    main()
