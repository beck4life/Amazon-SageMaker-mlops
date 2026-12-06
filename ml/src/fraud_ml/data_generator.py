"""Synthetic transaction fraud dataset generator (v1 baseline and v2 shifted)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

DatasetVersion = Literal["v1", "v2"]


def generate_fraud_dataset(
    n_samples: int = 3000,
    dataset_version: DatasetVersion = "v1",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic imbalanced transaction fraud dataset.

    v1: Baseline distribution (~5% fraud).
    v2: Shifted distribution (higher online/international velocity & larger amounts)
        used to simulate production data drift and retraining.
    """
    if dataset_version not in ("v1", "v2"):
        raise ValueError(f"Unsupported dataset_version: {dataset_version}")

    rng = np.random.default_rng(seed if dataset_version == "v1" else seed + 100)
    is_v2 = dataset_version == "v2"

    avg_amount_30d = rng.lognormal(mean=4.2 if not is_v2 else 4.4, sigma=0.6, size=n_samples)
    avg_amount_30d = np.clip(avg_amount_30d, 10.0, 5000.0)

    amount_multiplier = rng.lognormal(mean=0.0 if not is_v2 else 0.25, sigma=0.85, size=n_samples)
    amount = np.clip(avg_amount_30d * amount_multiplier, 1.0, 25000.0)

    hour_of_day = rng.integers(0, 24, size=n_samples)
    distance_from_home_km = rng.exponential(scale=18.0 if not is_v2 else 32.0, size=n_samples)
    distance_from_home_km = np.clip(distance_from_home_km, 0.0, 5000.0)

    tx_count_last_1h = rng.poisson(lam=1.2 if not is_v2 else 2.1, size=n_samples)
    tx_count_last_1h = np.clip(tx_count_last_1h, 0, 30)

    account_age_days = rng.integers(1, 3650, size=n_samples)
    is_international = rng.binomial(1, 0.12 if not is_v2 else 0.24, size=n_samples)
    card_present = rng.binomial(1, 0.55 if not is_v2 else 0.42, size=n_samples)

    merchant_category = rng.choice(
        ["groceries", "electronics", "travel", "entertainment", "crypto_exchange", "luxury_goods"],
        size=n_samples,
        p=[0.35, 0.22, 0.15, 0.15, 0.06, 0.07]
        if not is_v2
        else [0.25, 0.24, 0.16, 0.13, 0.12, 0.10],
    )
    channel = rng.choice(
        ["pos", "online", "mobile_app", "atm"],
        size=n_samples,
        p=[0.40, 0.30, 0.22, 0.08] if not is_v2 else [0.28, 0.40, 0.25, 0.07],
    )

    amount_ratio = amount / np.maximum(avg_amount_30d, 1.0)
    is_night = ((hour_of_day <= 5) | (hour_of_day >= 23)).astype(float)
    risky_merchant = np.isin(merchant_category, ["crypto_exchange", "luxury_goods"]).astype(float)
    online_no_card = ((channel == "online") & (card_present == 0)).astype(float)

    logit = (
        -7.0
        + 2.4 * np.log1p(amount_ratio)
        + 0.045 * np.minimum(distance_from_home_km, 300.0)
        + 1.6 * tx_count_last_1h
        + 3.5 * is_international
        + 3.0 * online_no_card
        + 3.8 * risky_merchant
        + 1.8 * is_night
        - 0.001 * account_age_days
        + rng.normal(0.0, 0.25, size=n_samples)
    )
    if is_v2:
        logit += 0.9 * (amount > 1500.0).astype(float)

    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.random(size=n_samples) < prob).astype(int)

    return pd.DataFrame(
        {
            "amount": np.round(amount, 2),
            "hour_of_day": hour_of_day.astype(int),
            "distance_from_home_km": np.round(distance_from_home_km, 2),
            "tx_count_last_1h": tx_count_last_1h.astype(int),
            "avg_amount_30d": np.round(avg_amount_30d, 2),
            "account_age_days": account_age_days.astype(int),
            "is_international": is_international.astype(int),
            "card_present": card_present.astype(int),
            "merchant_category": merchant_category,
            "channel": channel,
            "is_fraud": is_fraud,
        }
    )
