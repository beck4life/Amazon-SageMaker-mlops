"""Shared feature contract and defaults for Amazon SageMaker Fraud Detection MLOps."""

from __future__ import annotations

from pathlib import Path

NUMERIC_FEATURES: list[str] = [
    "amount",
    "hour_of_day",
    "distance_from_home_km",
    "tx_count_last_1h",
    "avg_amount_30d",
    "account_age_days",
    "is_international",
    "card_present",
]

CATEGORICAL_FEATURES: list[str] = [
    "merchant_category",
    "channel",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "is_fraud"

ALLOWED_MERCHANT_CATEGORIES: set[str] = {
    "groceries",
    "electronics",
    "travel",
    "entertainment",
    "crypto_exchange",
    "luxury_goods",
}

ALLOWED_CHANNELS: set[str] = {"pos", "online", "mobile_app", "atm"}

DEFAULT_REGISTRY_DIR: Path = Path("artifacts/registry")
DEFAULT_MIN_PR_AUC: float = 0.65
