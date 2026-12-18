<div align="center">

# Neural Pulse Engine

**A time-series anomaly-detection and adaptive-forecasting prototype for sensor data.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

</div>

## Overview

Neural Pulse Engine experiments with a small pipeline for sensor time-series data. It combines a classical anomaly detector with a sequence autoencoder, provides adaptive one-step forecasting, and exposes results through an API and dashboard.

The repository currently uses **synthetic sensor streams** for reproducible development and evaluation. It is a prototype, not a validated industrial monitoring product.

## Pipeline

```text
Synthetic / sensor records
          |
          v
Rolling and lag feature construction
          |
          +------------------------------+
          |                              |
          v                              v
Isolation Forest                 LSTM Autoencoder
          |                              |
          +--------------+---------------+
                         |
                         v
                 Weighted anomaly score
                         |
               +---------+----------+
               |                    |
               v                    v
        Adaptive forecast       Detection result
               |                    |
               +----------+---------+
                          |
                          v
                 FastAPI / Streamlit
```

## Implemented components

- **Feature engineering:** rolling statistics, lag features, normalization, and fixed-size windows.
- **Anomaly detection:** Isolation Forest and an LSTM autoencoder, combined through a weighted ensemble score.
- **Forecasting:** adaptive exponential smoothing for a primary sensor series.
- **Online processing loop:** maintains a rolling buffer and scores the latest available window after model warm-up.
- **API:** FastAPI health, sensor-listing, detection, and buffer-reset endpoints.
- **Dashboard:** Streamlit interface for exploring the prototype.
- **Evaluation:** offline script that creates a synthetic stream, uses a chronological 70/30 split for anomaly evaluation, and reports anomaly and forecast metrics.
- **Tests:** focused tests for feature construction, anomaly scoring, and API behavior.

## Quick start

```bash
git clone https://github.com/pratiksolanki8080-commits/neural-pulse-engine
cd neural-pulse-engine
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run the offline evaluation:

```bash
python -m src.pipeline.run_offline_eval
```

Start the API:

```bash
uvicorn src.api.main:app --reload --port 8000
```

Start the dashboard in a separate terminal:

```bash
streamlit run src/dashboard/app.py
```

## Example API request

After starting the API and allowing its startup warm-up to complete:

```bash
curl -X POST "http://127.0.0.1:8000/detect" \
  -H "Content-Type: application/json" \
  -d '{"values":{"sensor_0":0.42,"sensor_1":0.18,"sensor_2":0.73,"sensor_3":0.31,"sensor_4":0.55,"sensor_5":0.27}}'
```

The exact sensor fields depend on the active configuration.

## Technology

- Python, NumPy, pandas
- PyTorch, scikit-learn
- FastAPI, Uvicorn, Streamlit
- Pydantic, YAML configuration
- Docker, pytest

## Evaluation notes

Run the evaluation script to generate `docs/evaluation_report.md` with metrics from the configured synthetic scenario. Results on synthetic data are useful for testing the pipeline, but they should not be interpreted as evidence of real-world industrial performance.

## Current scope and limitations

- The active pipeline processes tabular sensor time series; multimodal text-log fusion is not implemented.
- The LSTM autoencoder and Isolation Forest are fitted during warm-up. The live loop updates the adaptive forecaster, but does not retrain the anomaly models on each new record.
- Drift detection, Kafka/MQTT ingestion, model monitoring, and production deployment hardening remain future work.
- The current API warm-up uses generated synthetic data, not a site-specific historical dataset.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Roadmap

- Add a documented real-data ingestion interface.
- Expand tests for streaming state and API edge cases.
- Add calibrated threshold analysis and baseline comparisons.
- Explore drift monitoring and optional streaming connectors.

## Author

**Pratik Solanki** · [GitHub](https://github.com/pratiksolanki8080-commits) · [Email](mailto:pratiksolanki8080@gmail.com)

