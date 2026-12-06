"""Pydantic v2 API contracts for fraud scoring and observability."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MerchantCategory = Literal[
    "groceries",
    "electronics",
    "travel",
    "entertainment",
    "crypto_exchange",
    "luxury_goods",
]
Channel = Literal["pos", "online", "mobile_app", "atm"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
RecommendedAction = Literal["APPROVE", "CHALLENGE_2FA", "BLOCK"]


class TransactionRequest(BaseModel):
    amount: float = Field(..., gt=0, le=100_000, description="Transaction amount in USD")
    hour_of_day: int = Field(..., ge=0, le=23)
    distance_from_home_km: float = Field(..., ge=0, le=20_000)
    tx_count_last_1h: int = Field(..., ge=0, le=100)
    avg_amount_30d: float = Field(..., gt=0, le=100_000)
    account_age_days: int = Field(..., ge=0, le=36_500)
    is_international: int = Field(..., ge=0, le=1)
    card_present: int = Field(..., ge=0, le=1)
    merchant_category: MerchantCategory
    channel: Channel


class FraudPredictionResponse(BaseModel):
    fraud_probability: float
    risk_level: RiskLevel
    recommended_action: RecommendedAction
    model_version: str
    predictor_backend: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    predictor_backend: str


class ModelInfoResponse(BaseModel):
    model_version: str
    model_name: str
    dataset_version: str
    predictor_backend: str
    metrics: dict[str, float]
    promoted_at: str


class MetricsResponse(BaseModel):
    total_predictions: int
    high_risk_count: int
    fraud_alert_rate: float
    avg_latency_ms: float
    predictions_by_version: dict[str, int]
