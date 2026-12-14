from __future__ import annotations

from typing import List, Optional

import numpy as np


class AdaptiveExponentialSmoothing:
    """
    Simple but effective online exponential smoothing.
    Updates with every new observation — no batch retraining needed.
    """

    def __init__(self, alpha: float = 0.3):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.level_: Optional[float] = None
        self.history: List[float] = []

    def update(self, value: float) -> float:
        """Ingest one point and return the one-step-ahead forecast that was active."""
        if self.level_ is None:
            self.level_ = float(value)
            forecast = float(value)
        else:
            forecast = self.level_
            self.level_ = self.alpha * float(value) + (1.0 - self.alpha) * self.level_
        self.history.append(float(value))
        return forecast

    def predict(self, horizon: int = 1) -> np.ndarray:
        if self.level_ is None:
            return np.zeros(horizon)
        return np.full(horizon, self.level_, dtype=float)

    def forecast_residual(self, value: float) -> float:
        """Return residual of the current forecast vs actual (before update)."""
        if self.level_ is None:
            return 0.0
        return float(value) - self.level_
