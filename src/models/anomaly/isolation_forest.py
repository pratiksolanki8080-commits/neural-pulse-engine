from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    """Thin wrapper around sklearn IsolationForest with a consistent interface."""

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.04,
        random_state: int = 42,
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self._fitted = False

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(X)
        self._fitted = True
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Higher score = more anomalous (we invert sklearn's decision_function)."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before scoring")
        # decision_function: higher = more normal → invert
        return -self.model.decision_function(X)

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        scores = self.score_samples(X)
        if threshold is None:
            # fall back to model's internal contamination logic
            raw = self.model.predict(X)
            return (raw == -1).astype(int)
        return (scores >= threshold).astype(int)
