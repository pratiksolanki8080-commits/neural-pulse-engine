from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.models.anomaly.autoencoder import AutoencoderDetector
from src.models.anomaly.isolation_forest import IsolationForestDetector


class AnomalyEnsemble:
    """
    Combines Isolation Forest (tabular window features) and
    LSTM Autoencoder (sequential windows) into a single score.
    """

    def __init__(
        self,
        iforest: IsolationForestDetector,
        autoencoder: AutoencoderDetector,
        weights: Optional[Dict[str, float]] = None,
        threshold_quantile: float = 0.96,
    ):
        self.iforest = iforest
        self.autoencoder = autoencoder
        self.weights = weights or {"isolation_forest": 0.4, "autoencoder": 0.6}
        self.threshold_quantile = threshold_quantile
        self.threshold_: Optional[float] = None

    def fit(
        self,
        X_flat: np.ndarray,
        X_windows: np.ndarray,
    ) -> "AnomalyEnsemble":
        self.iforest.fit(X_flat)
        self.autoencoder.fit(X_windows)

        # calibrate threshold on training scores
        scores = self.score_samples(X_flat, X_windows)
        self.threshold_ = float(np.quantile(scores, self.threshold_quantile))
        return self

    def score_samples(self, X_flat: np.ndarray, X_windows: np.ndarray) -> np.ndarray:
        s_if = self.iforest.score_samples(X_flat)
        s_ae = self.autoencoder.score_samples(X_windows)

        # align lengths (windows are shorter)
        min_len = min(len(s_if), len(s_ae))
        s_if = s_if[-min_len:]
        s_ae = s_ae[-min_len:]

        # robust min-max style normalization per batch
        def _norm(s: np.ndarray) -> np.ndarray:
            lo, hi = np.percentile(s, [5, 95])
            if hi - lo < 1e-8:
                return np.zeros_like(s)
            return np.clip((s - lo) / (hi - lo), 0.0, 1.0)

        s_if_n = _norm(s_if)
        s_ae_n = _norm(s_ae)

        w_if = self.weights.get("isolation_forest", 0.4)
        w_ae = self.weights.get("autoencoder", 0.6)
        return w_if * s_if_n + w_ae * s_ae_n

    def predict(self, X_flat: np.ndarray, X_windows: np.ndarray) -> np.ndarray:
        scores = self.score_samples(X_flat, X_windows)
        thr = self.threshold_ if self.threshold_ is not None else np.quantile(scores, self.threshold_quantile)
        return (scores >= thr).astype(int)
