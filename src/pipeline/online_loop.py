from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

from src.data.features import StreamingFeatureBuilder
from src.models.anomaly.autoencoder import AutoencoderDetector
from src.models.anomaly.ensemble import AnomalyEnsemble
from src.models.anomaly.isolation_forest import IsolationForestDetector
from src.models.forecast.adaptive_esm import AdaptiveExponentialSmoothing
from src.models.fusion import DetectionResult, fuse
from src.utils.config import AppConfig, load_config
from src.utils.logging import setup_logging

logger = setup_logging(__name__)


class OnlinePulseEngine:
    """
    High-level online loop:
    - maintains a rolling buffer
    - builds features
    - scores with ensemble
    - updates adaptive forecast
    - emits DetectionResult objects
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.cfg = config or load_config()
        self.feature_cols: List[str] = []
        self.buffer: List[Dict[str, float]] = []
        self.max_buffer = max(self.cfg.data.window_size * 4, 256)

        self.feature_builder: Optional[StreamingFeatureBuilder] = None
        self.ensemble: Optional[AnomalyEnsemble] = None
        self.forecaster = AdaptiveExponentialSmoothing(
            alpha=self.cfg.forecast.adaptive_esm.alpha
        )
        self._is_warm = False

    def _ensure_feature_builder(self, feature_cols: List[str]) -> None:
        if self.feature_builder is None:
            self.feature_cols = feature_cols
            self.feature_builder = StreamingFeatureBuilder(
                feature_cols=feature_cols,
                rolling_windows=self.cfg.features.rolling_windows,
                n_lags=self.cfg.features.n_lags,
                normalize=self.cfg.features.normalize,
            )

    def warm_up(self, df: pd.DataFrame, feature_cols: List[str]) -> None:
        """Fit models on an initial historical batch."""
        logger.info("Warming up engine on %d points...", len(df))
        self._ensure_feature_builder(feature_cols)

        assert self.feature_builder is not None
        feats = self.feature_builder.transform(df, fit=True)
        X_flat = feats.values.astype(np.float32)

        window_size = self.cfg.data.window_size
        X_windows, ends = self.feature_builder.make_windows(
            feats, window_size=window_size, step=self.cfg.data.step_size
        )

        # align flat features to window ends
        X_flat_aligned = X_flat[ends]

        iforest = IsolationForestDetector(
            n_estimators=self.cfg.anomaly.isolation_forest.n_estimators,
            contamination=self.cfg.anomaly.isolation_forest.contamination,
            random_state=self.cfg.anomaly.isolation_forest.random_state,
        )
        autoencoder = AutoencoderDetector(
            n_features=X_windows.shape[-1],
            latent_dim=self.cfg.anomaly.autoencoder.latent_dim,
            hidden_dims=self.cfg.anomaly.autoencoder.hidden_dims,
            lr=self.cfg.anomaly.autoencoder.lr,
            epochs=self.cfg.anomaly.autoencoder.epochs,
            batch_size=self.cfg.anomaly.autoencoder.batch_size,
        )

        self.ensemble = AnomalyEnsemble(
            iforest=iforest,
            autoencoder=autoencoder,
            weights=self.cfg.anomaly.ensemble.weights,
            threshold_quantile=self.cfg.anomaly.ensemble.threshold_quantile,
        )
        self.ensemble.fit(X_flat_aligned, X_windows)

        # seed forecaster on primary sensor
        primary = feature_cols[0]
        for v in df[primary].values:
            self.forecaster.update(float(v))

        self._is_warm = True
        logger.info("Warm-up complete. Threshold=%.4f", self.ensemble.threshold_)

    def process_record(self, record: Dict[str, Any]) -> Optional[DetectionResult]:
        if not self._is_warm or self.ensemble is None or self.feature_builder is None:
            raise RuntimeError("Engine must be warmed up before processing live records")

        # keep only feature values in buffer
        point = {c: float(record[c]) for c in self.feature_cols}
        self.buffer.append(point)
        if len(self.buffer) > self.max_buffer:
            self.buffer = self.buffer[-self.max_buffer :]

        if len(self.buffer) < self.cfg.data.window_size:
            return None

        df = pd.DataFrame(self.buffer)
        feats = self.feature_builder.transform(df, fit=False)
        X_flat = feats.values.astype(np.float32)
        X_windows, ends = self.feature_builder.make_windows(
            feats, window_size=self.cfg.data.window_size, step=1
        )
        if len(X_windows) == 0:
            return None

        # score only the latest window
        latest_flat = X_flat[ends[-1] : ends[-1] + 1]
        latest_window = X_windows[-1:]
        score = float(self.ensemble.score_samples(latest_flat, latest_window)[0])
        threshold = self.ensemble.threshold_ or 0.5

        primary_val = point[self.feature_cols[0]]
        residual = self.forecaster.forecast_residual(primary_val)
        forecast_next = self.forecaster.predict(horizon=1)[0]
        self.forecaster.update(primary_val)

        return fuse(
            anomaly_score=score,
            threshold=threshold,
            forecast_value=forecast_next,
            residual=residual,
            extra={"primary_sensor": self.feature_cols[0]},
        )

    def run_stream(self, records: Iterator[Dict[str, Any]]) -> Iterator[DetectionResult]:
        for rec in records:
            result = self.process_record(rec)
            if result is not None:
                yield result
