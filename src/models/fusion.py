from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class DetectionResult:
    is_anomaly: bool
    score: float
    severity: str
    confidence: float
    forecast_next: Optional[float]
    residual: Optional[float]
    explanation: Dict[str, Any]


def severity_from_score(score: float, threshold: float) -> str:
    if score < threshold:
        return "normal"
    ratio = score / max(threshold, 1e-8)
    if ratio < 1.3:
        return "low"
    if ratio < 2.0:
        return "medium"
    return "high"


def fuse(
    anomaly_score: float,
    threshold: float,
    forecast_value: Optional[float] = None,
    residual: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> DetectionResult:
    is_anom = anomaly_score >= threshold
    # simple confidence: how far above/below threshold
    dist = abs(anomaly_score - threshold)
    confidence = float(np.clip(0.5 + dist / (threshold + 1e-8), 0.0, 0.99))

    explanation = {
        "anomaly_score": float(anomaly_score),
        "threshold": float(threshold),
        "distance_to_threshold": float(anomaly_score - threshold),
    }
    if residual is not None:
        explanation["forecast_residual"] = float(residual)
    if extra:
        explanation.update(extra)

    return DetectionResult(
        is_anomaly=bool(is_anom),
        score=float(anomaly_score),
        severity=severity_from_score(anomaly_score, threshold),
        confidence=confidence,
        forecast_next=float(forecast_value) if forecast_value is not None else None,
        residual=float(residual) if residual is not None else None,
        explanation=explanation,
    )
