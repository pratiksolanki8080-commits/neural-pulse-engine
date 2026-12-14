from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class StreamingFeatureBuilder:
    """
    Builds windowed statistical + lag features suitable for both
    classical models and as input to sequence models.
    """

    def __init__(
        self,
        feature_cols: List[str],
        rolling_windows: List[int] | None = None,
        n_lags: int = 5,
        normalize: bool = True,
    ):
        self.feature_cols = feature_cols
        self.rolling_windows = rolling_windows or [5, 15, 30]
        self.n_lags = n_lags
        self.normalize = normalize
        self.scaler: Optional[StandardScaler] = None
        self._fitted = False

    def transform(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        frames = [df[self.feature_cols].copy()]

        # Rolling stats
        for w in self.rolling_windows:
            rolled = df[self.feature_cols].rolling(window=w, min_periods=1)
            frames.append(rolled.mean().add_suffix(f"_mean_{w}"))
            frames.append(rolled.std().add_suffix(f"_std_{w}").fillna(0.0))
            frames.append(rolled.min().add_suffix(f"_min_{w}"))
            frames.append(rolled.max().add_suffix(f"_max_{w}"))

        # Lags
        if self.n_lags > 0:
            for lag in range(1, self.n_lags + 1):
                frames.append(
                    df[self.feature_cols].shift(lag).add_suffix(f"_lag_{lag}").bfill()
                )

        # Simple slope (difference)
        frames.append(df[self.feature_cols].diff().add_suffix("_diff").fillna(0.0))

        out = pd.concat(frames, axis=1)

        if self.normalize:
            if fit or not self._fitted:
                self.scaler = StandardScaler()
                values = self.scaler.fit_transform(out.values)
                self._fitted = True
            else:
                assert self.scaler is not None
                values = self.scaler.transform(out.values)
            out = pd.DataFrame(values, columns=out.columns, index=out.index)

        return out

    def make_windows(
        self, features: pd.DataFrame, window_size: int, step: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert flat feature matrix into sliding windows for sequence models.
        Returns (X_windows, end_indices)
        """
        values = features.values.astype(np.float32)
        n = len(values)
        windows = []
        ends = []
        for end in range(window_size - 1, n, step):
            start = end - window_size + 1
            windows.append(values[start : end + 1])
            ends.append(end)
        if not windows:
            return np.empty((0, window_size, values.shape[1]), dtype=np.float32), np.array([])
        return np.stack(windows, axis=0), np.array(ends, dtype=int)
