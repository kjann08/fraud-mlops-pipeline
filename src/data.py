"""Data generation and data quality checks for the fraud pipeline.

The transactions are SIMULATED. Fraud patterns are written in as assumptions
(night hours, new devices, bursts, far from home, risky merchants), so model
scores show that the pipeline works, not real world performance.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "amount",
    "hour",
    "is_new_device",
    "txn_last_hour",
    "distance_from_home_km",
    "merchant_risk",
]
TARGET = "is_fraud"


class DataQualityError(ValueError):
    """Raised when the data fails a quality check."""


def generate(n_rows: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = np.round(rng.lognormal(mean=6.5, sigma=1.0, size=n_rows), 2)
    hour = rng.integers(0, 24, size=n_rows)
    is_new_device = rng.binomial(1, 0.10, size=n_rows)
    txn_last_hour = rng.poisson(0.8, size=n_rows)
    distance = np.round(rng.exponential(8.0, size=n_rows), 2)
    merchant_risk = np.round(rng.beta(2, 8, size=n_rows), 3)

    night = ((hour <= 4) | (hour >= 23)).astype(int)
    score = (
        -9.3
        + 0.5 * np.log1p(amount)
        + 1.8 * night
        + 2.0 * is_new_device
        + 0.8 * txn_last_hour
        + 0.04 * distance
        + 4.0 * merchant_risk
    )
    prob = 1 / (1 + np.exp(-score))
    is_fraud = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "amount": amount,
            "hour": hour,
            "is_new_device": is_new_device,
            "txn_last_hour": txn_last_hour,
            "distance_from_home_km": distance,
            "merchant_risk": merchant_risk,
            TARGET: is_fraud,
        }
    )


def validate(df: pd.DataFrame) -> dict:
    """Run data quality checks. Raise DataQualityError with every problem found."""
    problems = []

    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise DataQualityError(f"Missing columns: {missing_cols}")

    null_counts = df[FEATURES + [TARGET]].isna().sum()
    for col, n in null_counts.items():
        if n > 0:
            problems.append(f"{col}: {n} missing values")

    if (df["amount"] <= 0).any():
        problems.append("amount: values must be greater than 0")
    if not df["hour"].between(0, 23).all():
        problems.append("hour: values must be between 0 and 23")
    for col in ("is_new_device", TARGET):
        if not df[col].isin([0, 1]).all():
            problems.append(f"{col}: values must be 0 or 1")
    if (df["txn_last_hour"] < 0).any():
        problems.append("txn_last_hour: values cannot be negative")
    if (df["distance_from_home_km"] < 0).any():
        problems.append("distance_from_home_km: values cannot be negative")
    if not df["merchant_risk"].between(0, 1).all():
        problems.append("merchant_risk: values must be between 0 and 1")
    if df[TARGET].nunique() < 2:
        problems.append("target has only one class")

    if problems:
        raise DataQualityError("; ".join(problems))

    return {
        "rows": int(len(df)),
        "fraud_rate": round(float(df[TARGET].mean()), 4),
        "checks_passed": True,
    }
