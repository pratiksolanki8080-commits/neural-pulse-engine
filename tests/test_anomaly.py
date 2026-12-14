import numpy as np

from src.data.features import StreamingFeatureBuilder
from src.data.synthetic import generate_synthetic_stream
from src.models.anomaly.isolation_forest import IsolationForestDetector
from src.models.anomaly.ensemble import AnomalyEnsemble
from src.models.anomaly.autoencoder import AutoencoderDetector


def test_isolation_forest_runs():
    stream = generate_synthetic_stream(n_points=300, n_features=4, seed=2)
    builder = StreamingFeatureBuilder(stream.feature_cols, normalize=True)
    feats = builder.transform(stream.df, fit=True)
    X = feats.values

    model = IsolationForestDetector(n_estimators=50, contamination=0.05, random_state=0)
    model.fit(X)
    scores = model.score_samples(X)
    assert len(scores) == len(X)
    assert np.isfinite(scores).all()


def test_ensemble_threshold():
    stream = generate_synthetic_stream(n_points=400, n_features=3, seed=3)
    builder = StreamingFeatureBuilder(stream.feature_cols, n_lags=2, normalize=True)
    feats = builder.transform(stream.df, fit=True)
    X_flat = feats.values.astype(np.float32)
    X_win, ends = builder.make_windows(feats, window_size=12)
    X_flat = X_flat[ends]

    iforest = IsolationForestDetector(n_estimators=40, contamination=0.05, random_state=1)
    # tiny autoencoder for speed
    ae = AutoencoderDetector(
        n_features=X_win.shape[-1],
        latent_dim=4,
        hidden_dims=[16, 8],
        epochs=2,
        batch_size=32,
    )
    ensemble = AnomalyEnsemble(iforest, ae, threshold_quantile=0.9)
    ensemble.fit(X_flat, X_win)
    assert ensemble.threshold_ is not None
    preds = ensemble.predict(X_flat, X_win)
    assert set(np.unique(preds)).issubset({0, 1})
