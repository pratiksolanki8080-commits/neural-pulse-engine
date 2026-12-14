from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data.synthetic import generate_synthetic_stream
from src.pipeline.online_loop import OnlinePulseEngine
from src.utils.config import load_config
from src.utils.logging import setup_logging

logger = setup_logging(__name__)
cfg = load_config()

app = FastAPI(
    title=cfg.api.title,
    version=cfg.api.version,
    description="Real-time multimodal anomaly detection + adaptive forecasting API",
)

# Global engine instance (warmed on startup)
engine: Optional[OnlinePulseEngine] = None


class SensorPoint(BaseModel):
    values: Dict[str, float] = Field(..., description="Map of sensor_name -> value")
    timestamp: Optional[str] = None


class DetectionResponse(BaseModel):
    is_anomaly: bool
    score: float
    severity: str
    confidence: float
    forecast_next: Optional[float]
    residual: Optional[float]
    explanation: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    warm: bool
    version: str


@app.on_event("startup")
def startup() -> None:
    global engine
    logger.info("Starting Neural Pulse Engine API...")
    engine = OnlinePulseEngine(cfg)

    # Warm up on synthetic data so the service is immediately usable
    stream = generate_synthetic_stream(
        n_points=min(2000, cfg.data.synthetic.n_points),
        n_features=cfg.data.n_features,
        anomaly_rate=cfg.data.synthetic.anomaly_rate,
        seed=cfg.data.synthetic.seed,
    )
    engine.warm_up(stream.df, stream.feature_cols)
    logger.info("Engine warmed and ready.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        warm=bool(engine and engine._is_warm),
        version=cfg.project.version,
    )


@app.post("/detect", response_model=DetectionResponse)
def detect(point: SensorPoint) -> DetectionResponse:
    if engine is None or not engine._is_warm:
        raise HTTPException(status_code=503, detail="Engine not ready")

    # Ensure all expected sensors are present; fill missing with 0.0
    record = {c: point.values.get(c, 0.0) for c in engine.feature_cols}
    if point.timestamp:
        record["timestamp"] = point.timestamp

    result = engine.process_record(record)
    if result is None:
        raise HTTPException(
            status_code=400,
            detail="Not enough points in buffer yet. Send more records to fill the window.",
        )

    return DetectionResponse(
        is_anomaly=result.is_anomaly,
        score=result.score,
        severity=result.severity,
        confidence=result.confidence,
        forecast_next=result.forecast_next,
        residual=result.residual,
        explanation=result.explanation,
    )


@app.get("/sensors")
def list_sensors() -> Dict[str, List[str]]:
    if engine is None:
        return HTTPException(status_code=503, detail="Engine not ready")
    return {"sensors": engine.feature_cols}


@app.post("/reset_buffer")
def reset_buffer() -> Dict[str, str]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not ready")
    engine.buffer = []
    return {"status": "buffer cleared"}
