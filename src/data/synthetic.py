from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class SyntheticStream:
    """Container for a generated multi-variate stream with anomaly labels."""

    df: pd.DataFrame
    feature_cols: list[str]
    label_col: str = "is_anomaly"


def generate_synthetic_stream(
    n_points: int = 5000,
    n_features: int = 6,
    anomaly_rate: float = 0.04,
    noise_level: float = 0.15,
    seed: int = 42,
) -> SyntheticStream:
    """
    Generate a realistic-looking industrial / IoT multivariate time series
    with planted point and collective anomalies.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_points)

    # Base seasonal + trend signals
    data = {}
    for i in range(n_features):
        period = 40 + i * 17
        trend = 0.0008 * t * (1 if i % 2 == 0 else -1)
        seasonal = np.sin(2 * np.pi * t / period) + 0.4 * np.cos(2 * np.pi * t / (period * 2.3))
        noise = rng.normal(0, noise_level, size=n_points)
        data[f"sensor_{i}"] = trend + seasonal + noise

    df = pd.DataFrame(data)
    df["timestamp"] = pd.date_range("2024-01-01", periods=n_points, freq="min")

    # Plant anomalies
    labels = np.zeros(n_points, dtype=int)
    n_anomalies = int(n_points * anomaly_rate)

    # Point anomalies
    point_idx = rng.choice(n_points, size=n_anomalies // 2, replace=False)
    for idx in point_idx:
        feat = rng.integers(0, n_features)
        df.iloc[idx, feat] += rng.choice([-1, 1]) * rng.uniform(3.5, 6.0)
        labels[idx] = 1

    # Collective / contextual anomalies (short bursts)
    remaining = n_anomalies - len(point_idx)
    burst_starts = rng.choice(n_points - 20, size=max(1, remaining // 8), replace=False)
    for start in burst_starts:
        length = int(rng.integers(4, 12))
        end = min(n_points, start + length)
        feat = rng.integers(0, n_features)
        df.iloc[start:end, feat] += rng.choice([-1, 1]) * rng.uniform(2.5, 4.5)
        labels[start:end] = 1

    df["is_anomaly"] = labels
    feature_cols = [c for c in df.columns if c.startswith("sensor_")]
    return SyntheticStream(df=df, feature_cols=feature_cols)
