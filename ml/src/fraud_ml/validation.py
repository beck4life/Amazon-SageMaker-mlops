"""Data contract validation executed before training."""

from __future__ import annotations

import pandas as pd

from fraud_ml.config import (
    ALL_FEATURES,
    ALLOWED_CHANNELS,
    ALLOWED_MERCHANT_CATEGORIES,
    TARGET_COLUMN,
)


class DataValidationError(ValueError):
    """Raised when input training data violates the fraud feature contract."""


def validate_fraud_dataframe(df: pd.DataFrame) -> None:
    """Validate required columns, nulls, value ranges, and target balance."""
    required = set(ALL_FEATURES + [TARGET_COLUMN])
    missing = required - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")

    if len(df) < 100:
        raise DataValidationError(f"Dataset too small ({len(df)} rows); need at least 100.")

    if df[ALL_FEATURES + [TARGET_COLUMN]].isna().any().any():
        raise DataValidationError("Dataset contains null values in required columns.")

    if (df["amount"] <= 0).any():
        raise DataValidationError("Column 'amount' must be strictly positive.")

    if (~df["hour_of_day"].between(0, 23)).any():
        raise DataValidationError("Column 'hour_of_day' must be in [0, 23].")

    if (df["distance_from_home_km"] < 0).any():
        raise DataValidationError("Column 'distance_from_home_km' must be non-negative.")

    invalid_merchants = set(df["merchant_category"].unique()) - ALLOWED_MERCHANT_CATEGORIES
    if invalid_merchants:
        raise DataValidationError(f"Invalid merchant categories: {sorted(invalid_merchants)}")

    invalid_channels = set(df["channel"].unique()) - ALLOWED_CHANNELS
    if invalid_channels:
        raise DataValidationError(f"Invalid channels: {sorted(invalid_channels)}")

    fraud_count = int(df[TARGET_COLUMN].sum())
    if fraud_count < 5 or fraud_count == len(df):
        raise DataValidationError(
            f"Target '{TARGET_COLUMN}' must contain both classes (fraud_count={fraud_count})."
        )
