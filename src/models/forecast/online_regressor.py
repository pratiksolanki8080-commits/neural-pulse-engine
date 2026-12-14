from __future__ import annotations

from typing import Optional

import numpy as np
from river import linear_model, optim, preprocessing


class OnlineRegressor:
    """
    Online linear regressor using River.
    Learns from each sample and can predict the next value
    given a feature vector (lags + rolling stats).
    """

    def __init__(self, learning_rate: float = 0.01, l2: float = 0.001):
        self.model = preprocessing.StandardScaler()
        self.model |= linear_model.LinearRegression(
            optimizer=optim.SGD(learning_rate),
            l2=l2,
        )
        self._last_prediction: Optional[float] = None

    def learn_one(self, x: dict, y: float) -> None:
        self.model.learn_one(x, y)

    def predict_one(self, x: dict) -> float:
        pred = self.model.predict_one(x)
        self._last_prediction = float(pred) if pred is not None else 0.0
        return self._last_prediction

    def residual(self, y_true: float) -> float:
        if self._last_prediction is None:
            return 0.0
        return float(y_true) - self._last_prediction
