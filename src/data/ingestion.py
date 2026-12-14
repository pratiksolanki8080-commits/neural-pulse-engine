from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from src.data.synthetic import SyntheticStream, generate_synthetic_stream


def load_sample_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sample file not found: {path}")
    return pd.read_csv(path, parse_dates=["timestamp"] if "timestamp" in pd.read_csv(path, nrows=0).columns else None)


def stream_from_dataframe(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: Optional[str] = None,
) -> Iterator[dict]:
    """Yield one record at a time to simulate a live stream."""
    for idx, row in df.iterrows():
        record = {col: float(row[col]) for col in feature_cols}
        record["_index"] = int(idx) if isinstance(idx, (int, float)) else idx
        if label_col and label_col in df.columns:
            record["is_anomaly"] = int(row[label_col])
        if "timestamp" in df.columns:
            record["timestamp"] = row["timestamp"]
        yield record


def get_demo_stream(
    n_points: int = 5000,
    n_features: int = 6,
    anomaly_rate: float = 0.04,
    seed: int = 42,
) -> SyntheticStream:
    return generate_synthetic_stream(
        n_points=n_points,
        n_features=n_features,
        anomaly_rate=anomaly_rate,
        seed=seed,
    )
