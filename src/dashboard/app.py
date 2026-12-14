from __future__ import annotations

import time
from typing import List

import numpy as np
import pandas as pd
import streamlit as st

from src.data.synthetic import generate_synthetic_stream
from src.pipeline.online_loop import OnlinePulseEngine
from src.utils.config import load_config

st.set_page_config(
    page_title="Neural Pulse Engine",
    page_icon="⚡",
    layout="wide",
)

cfg = load_config()


@st.cache_resource
def get_engine() -> OnlinePulseEngine:
    engine = OnlinePulseEngine(cfg)
    stream = generate_synthetic_stream(
        n_points=1500,
        n_features=cfg.data.n_features,
        anomaly_rate=cfg.data.synthetic.anomaly_rate,
        seed=cfg.data.synthetic.seed,
    )
    engine.warm_up(stream.df, stream.feature_cols)
    return engine


def main() -> None:
    st.title("⚡ Neural Pulse Engine")
    st.caption("Real-time anomaly detection + adaptive forecasting demo")

    engine = get_engine()

    col1, col2, col3 = st.columns(3)
    with col1:
        n_points = st.slider("Stream length", 200, 2000, 800, 50)
    with col2:
        anomaly_rate = st.slider("Anomaly rate", 0.01, 0.15, 0.05, 0.01)
    with col3:
        speed = st.select_slider("Playback speed", options=[0.0, 0.01, 0.05, 0.1], value=0.01)

    if st.button("Generate & Run Stream", type="primary"):
        stream = generate_synthetic_stream(
            n_points=n_points,
            n_features=cfg.data.n_features,
            anomaly_rate=anomaly_rate,
            seed=int(time.time()) % 10000,
        )
        df = stream.df
        feature_cols = stream.feature_cols

        # re-warm lightly on first half so models see distribution
        warm_df = df.iloc[: max(200, n_points // 3)]
        engine.warm_up(warm_df, feature_cols)
        engine.buffer = []

        chart_placeholder = st.empty()
        metrics_placeholder = st.empty()
        log_placeholder = st.empty()

        scores: List[float] = []
        preds: List[int] = []
        actuals: List[int] = []
        primary_series: List[float] = []
        timestamps: List[int] = []

        primary = feature_cols[0]

        for i, row in df.iterrows():
            record = {c: float(row[c]) for c in feature_cols}
            result = engine.process_record(record)

            primary_series.append(float(row[primary]))
            timestamps.append(int(i) if not isinstance(i, int) else i)

            if result is not None:
                scores.append(result.score)
                preds.append(int(result.is_anomaly))
                actuals.append(int(row["is_anomaly"]))

                # live metrics
                tp = sum(p == 1 and a == 1 for p, a in zip(preds, actuals))
                fp = sum(p == 1 and a == 0 for p, a in zip(preds, actuals))
                fn = sum(p == 0 and a == 1 for p, a in zip(preds, actuals))
                precision = tp / (tp + fp) if (tp + fp) else 0.0
                recall = tp / (tp + fn) if (tp + fn) else 0.0

                metrics_placeholder.metric(
                    label="Live Precision / Recall",
                    value=f"{precision:.2f} / {recall:.2f}",
                    delta=f"alerts: {sum(preds)}",
                )

                if result.is_anomaly:
                    log_placeholder.warning(
                        f"t={i} | severity={result.severity} | score={result.score:.3f} | "
                        f"confidence={result.confidence:.2f} | residual={result.residual:.3f}"
                    )

            # update chart every few steps
            if len(primary_series) % 5 == 0:
                plot_df = pd.DataFrame(
                    {
                        "t": timestamps,
                        primary: primary_series,
                    }
                )
                chart_placeholder.line_chart(plot_df.set_index("t")[primary])

            if speed > 0:
                time.sleep(speed)

        st.success("Stream finished.")
        if preds:
            st.write(
                {
                    "total_points": len(preds),
                    "flagged": sum(preds),
                    "true_anomalies_in_eval": sum(actuals),
                }
            )


if __name__ == "__main__":
    main()
