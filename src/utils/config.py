from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "neural-pulse-engine"
    version: str = "0.1.0"


class SyntheticConfig(BaseModel):
    n_points: int = 5000
    anomaly_rate: float = 0.04
    noise_level: float = 0.15
    seed: int = 42


class DataConfig(BaseModel):
    window_size: int = 32
    step_size: int = 1
    n_features: int = 6
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)


class FeaturesConfig(BaseModel):
    rolling_windows: list[int] = Field(default_factory=lambda: [5, 15, 30])
    use_lags: bool = True
    n_lags: int = 5
    normalize: bool = True


class IsolationForestConfig(BaseModel):
    n_estimators: int = 200
    contamination: float = 0.04
    random_state: int = 42


class AutoencoderConfig(BaseModel):
    latent_dim: int = 16
    hidden_dims: list[int] = Field(default_factory=lambda: [64, 32])
    lr: float = 0.001
    epochs: int = 40
    batch_size: int = 64


class EnsembleConfig(BaseModel):
    weights: dict[str, float] = Field(
        default_factory=lambda: {"isolation_forest": 0.4, "autoencoder": 0.6}
    )
    threshold_quantile: float = 0.96


class AnomalyConfig(BaseModel):
    isolation_forest: IsolationForestConfig = Field(default_factory=IsolationForestConfig)
    autoencoder: AutoencoderConfig = Field(default_factory=AutoencoderConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)


class AdaptiveESMConfig(BaseModel):
    alpha: float = 0.3


class OnlineRegressorConfig(BaseModel):
    learning_rate: float = 0.01
    l2: float = 0.001


class ForecastConfig(BaseModel):
    adaptive_esm: AdaptiveESMConfig = Field(default_factory=AdaptiveESMConfig)
    online_regressor: OnlineRegressorConfig = Field(default_factory=OnlineRegressorConfig)


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    title: str = "Neural Pulse Engine API"
    version: str = "0.1.0"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load YAML config and validate into AppConfig."""
    if path is None:
        # default location relative to repo root
        candidates = [
            Path("configs/default.yaml"),
            Path(__file__).resolve().parents[2] / "configs" / "default.yaml",
        ]
        for c in candidates:
            if c.exists():
                path = c
                break
        else:
            return AppConfig()

    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    return AppConfig.model_validate(raw)
