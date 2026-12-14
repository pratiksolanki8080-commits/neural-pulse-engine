import numpy as np
import pandas as pd

from src.data.features import StreamingFeatureBuilder
from src.data.synthetic import generate_synthetic_stream


def test_feature_builder_shapes():
    stream = generate_synthetic_stream(n_points=200, n_features=4, seed=0)
    builder = StreamingFeatureBuilder(
        feature_cols=stream.feature_cols,
        rolling_windows=[5, 10],
        n_lags=3,
        normalize=True,
    )
    feats = builder.transform(stream.df, fit=True)
    assert len(feats) == len(stream.df)
    assert feats.shape[1] > len(stream.feature_cols)

    windows, ends = builder.make_windows(feats, window_size=16, step=1)
    assert windows.ndim == 3
    assert windows.shape[0] == len(ends)
    assert windows.shape[1] == 16


def test_no_nan_after_transform():
    stream = generate_synthetic_stream(n_points=100, n_features=3, seed=1)
    builder = StreamingFeatureBuilder(stream.feature_cols, normalize=True)
    feats = builder.transform(stream.df, fit=True)
    assert not feats.isna().any().any()
