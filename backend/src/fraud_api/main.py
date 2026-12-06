"""FastAPI application for decoupled Amazon SageMaker Fraud Detection scoring."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from fraud_api.config import Settings
from fraud_api.predictor import LocalArtifactPredictor, PredictorAdapter, SageMakerPredictor
from fraud_api.schemas import (
    FraudPredictionResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    RecommendedAction,
    RiskLevel,
    TransactionRequest,
)
from fraud_api.storage import PredictionStore


def _classify_risk(probability: float) -> tuple[RiskLevel, RecommendedAction]:
    if probability >= 0.70:
        return "HIGH", "BLOCK"
    if probability >= 0.35:
        return "MEDIUM", "CHALLENGE_2FA"
    return "LOW", "APPROVE"


def _build_default_predictor(settings: Settings) -> PredictorAdapter:
    if settings.predictor_backend == "sagemaker":
        return SageMakerPredictor(
            endpoint_name=settings.sagemaker_endpoint_name,
            aws_region=settings.aws_region,
            target_variant=settings.sagemaker_target_variant,
            version_label=settings.sagemaker_model_version_label,
        )
    return LocalArtifactPredictor(registry_dir=settings.registry_dir)


def create_app(
    predictor: PredictorAdapter | None = None,
    store: PredictionStore | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    active_predictor = predictor or _build_default_predictor(cfg)
    active_store = store or PredictionStore(db_path=cfg.db_path)

    app = FastAPI(
        title="Amazon SageMaker Fraud Detection MLOps API",
        version="0.1.0",
        description="Decoupled FastAPI backend consuming promoted Amazon SageMaker fraud models.",
    )

    origins = [origin.strip() for origin in cfg.cors_origins.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=active_predictor.is_loaded,
            predictor_backend=active_predictor.backend_name,
        )

    @app.get("/api/v1/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        if not active_predictor.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="No champion model loaded. Run training or configure Amazon SageMaker.",
            )
        meta = active_predictor.metadata()
        return ModelInfoResponse(
            model_version=meta.model_version,
            model_name=meta.model_name,
            dataset_version=meta.dataset_version,
            predictor_backend=meta.predictor_backend,
            metrics=meta.metrics,
            promoted_at=meta.promoted_at,
        )

    @app.post("/api/v1/fraud/predict", response_model=FraudPredictionResponse)
    def predict(payload: TransactionRequest) -> FraudPredictionResponse:
        if not active_predictor.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="No champion model loaded. Run training or configure Amazon SageMaker.",
            )
        start = time.perf_counter()
        features = payload.model_dump()
        probability = round(active_predictor.predict_proba(features), 4)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        risk_level, action = _classify_risk(probability)
        meta = active_predictor.metadata()

        active_store.log_prediction(
            model_version=meta.model_version,
            fraud_probability=probability,
            risk_level=risk_level,
            recommended_action=action,
            latency_ms=latency_ms,
            features=features,
        )

        return FraudPredictionResponse(
            fraud_probability=probability,
            risk_level=risk_level,
            recommended_action=action,
            model_version=meta.model_version,
            predictor_backend=meta.predictor_backend,
            latency_ms=latency_ms,
        )

    @app.get("/api/v1/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        return MetricsResponse(**active_store.get_metrics())

    @app.post("/api/v1/admin/reload-model", response_model=ModelInfoResponse)
    def reload_model() -> ModelInfoResponse:
        try:
            meta = active_predictor.reload()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return ModelInfoResponse(
            model_version=meta.model_version,
            model_name=meta.model_name,
            dataset_version=meta.dataset_version,
            predictor_backend=meta.predictor_backend,
            metrics=meta.metrics,
            promoted_at=meta.promoted_at,
        )

    return app


app = create_app()
