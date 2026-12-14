# Neural Pulse Engine

**Real-time multimodal anomaly detection + adaptive forecasting for streaming industrial & operational data.**

Built to demonstrate production-ready AI/ML engineering skills that MNC internship recruiters actually care about:
- End-to-end ML system design
- Streaming data pipelines
- Multimodal model fusion
- Online learning & concept drift handling
- Observability, evaluation, and deployment readiness

> This is not a toy notebook project. It is structured like something a small applied research / ML platform team would ship.

---

## What it does

Neural Pulse Engine ingests heterogeneous streaming signals (time-series sensor data + optional text logs + tabular metadata) and simultaneously:

1. **Detects anomalies** in near real-time using a hybrid of statistical + deep sequential models
2. **Forecasts** future values with adaptive models that update online
3. **Explains** why something was flagged (feature attribution + residual analysis)
4. **Surfaces** actionable alerts with confidence and severity

Target domains: manufacturing IoT, infrastructure monitoring, financial transaction streams, cloud metrics, etc.

---

## Why this project stands out for internships

Most student projects stop at:
- "I trained an LSTM on a CSV"
- "I made a Streamlit demo"

This one shows:

| Skill | How it's demonstrated |
|-------|-----------------------|
| **System design** | Clear separation of ingestion → feature store → model serving → evaluation |
| **Streaming mindset** | Online feature computation, windowed stats, concept-drift detection |
| **Modern ML stack** | PyTorch + scikit-learn + River (online ML) + FastAPI |
| **Multimodal thinking** | Time-series + tabular + optional text embeddings fused |
| **Production hygiene** | Config-driven, typed interfaces, logging, metrics, tests, Docker |
| **Research taste** | Hybrid classical + deep models, uncertainty quantification |
| **Communication** | Clean architecture docs, decision log, evaluation reports |

Recruiters at Google, Microsoft, Amazon, Meta, NVIDIA, Stripe, Jane Street, etc. look for exactly this signal.

---

## Architecture Overview

```
                    ┌────────────────────────────┐
                    │     Streaming Sources          │
                    │  (CSV replay / Kafka / MQTT)   │
                    └───────────────┬──────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │     Ingestion + Feature Eng    │
                    │  window stats, embeddings,     │
                    │  online normalizers            │
                    └───────────────┬──────────────┘
                                 │
              ┌────────────────┴───────────────┐
              │                              │
              ▼                              ▼
   ┌───────────────┐               ┌───────────────┐
   │  Anomaly Models │               │ Forecast Models│
   │  - Isolation    │               │ - Adaptive     │
   │    Forest       │               │   Exponential  │
   │  - Autoencoder  │               │   Smoothing    │
   │  - LSTM recon   │               │ - Online SGD   │
   │  - Ensemble     │               │ - Deep seq     │
   └──────────┬─────┘               └──────────┬─────┘
            │                              │
            └──────────────┬──────────────┘
                           │
                           ▼
              ┌────────────────────────────┐
              │     Fusion + Decision Layer      │
              │  severity, confidence, explain   │
              └───────────────┬──────────────┘
                           │
            ┌────────────┴────────────┐
            │                        │
            ▼                        ▼
   ┌─────────────┐          ┌─────────────┐
   │  FastAPI API  │          │  Dashboard   │
   │  + metrics    │          │  (Streamlit) │
   └─────────────┘          └─────────────┘
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/pratiksolanki8080-commits/neural-pulse-engine.git
cd neural-pulse-engine

# 2. Create environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Generate synthetic streaming data + run offline evaluation
python -m src.pipeline.run_offline_eval

# 4. Launch the API
uvicorn src.api.main:app --reload --port 8000

# 5. Launch the dashboard (separate terminal)
streamlit run src/dashboard/app.py
```

---

## Project Structure

```
neural-pulse-engine/
├── README.md
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── .gitignore
├── configs/
│   ├── default.yaml
│   └── production.yaml
├── data/
│   └── samples/               # small synthetic streams for demo
├── notebooks/
│   ├── 01_exploration.ipynb
│   └── 02_model_comparison.ipynb
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── ingestion.py
│   │   ├── features.py
│   │   └── synthetic.py
│   ├── models/
│   │   ├── anomaly/
│   │   │   ├── isolation_forest.py
│   │   │   ├── autoencoder.py
│   │   │   └── ensemble.py
│   │   ├── forecast/
│   │   │   ├── adaptive_esm.py
│   │   │   └── online_regressor.py
│   │   └── fusion.py
│   ├── pipeline/
│   │   ├── online_loop.py
│   │   └── run_offline_eval.py
│   ├── api/
│   │   └── main.py
│   ├── dashboard/
│   │   └── app.py
│   └── utils/
│       ├── metrics.py
│       ├── logging.py
│       └── config.py
├── tests/
│   ├── test_features.py
│   ├── test_anomaly.py
│   └── test_api.py
└── docs/
    ├── architecture.md
    ├── decisions.md
    └── evaluation_report.md
```

---

## Core Capabilities

### 1. Hybrid Anomaly Detection
- Isolation Forest (fast baseline, works on tabular window features)
- LSTM / Transformer autoencoder (sequential reconstruction error)
- Ensemble with learned or rule-based weighting
- Online threshold adaptation using residual quantiles

### 2. Adaptive Forecasting
- Exponential smoothing that updates with every new point
- Online linear / polynomial regressors (River)
- Optional deep sequence model for longer horizons
- Forecast residual fed back into anomaly score

### 3. Feature Engineering (streaming-friendly)
- Rolling mean / std / min / max / slope
- Lag features
- Seasonal indicators
- Simple text embeddings for log messages (optional modality)

### 4. Observability & Evaluation
- Precision / Recall / F1 at different contamination rates
- ROC-AUC / PR-AUC
- Forecast MAE / RMSE / MAPE
- Drift detection (ADWIN / Page-Hinkley)
- Structured logging + Prometheus-style metrics endpoint

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.11+ |
| Deep Learning | PyTorch |
| Classical + Online ML | scikit-learn, River |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Config | YAML + Pydantic |
| Packaging | Docker |
| Testing | pytest |
| Data | pandas, numpy, pyarrow |

---

## Design Decisions (short version)

Full decision log lives in `docs/decisions.md`.

- **Why hybrid models?** Pure deep models are data-hungry and slow to adapt. Pure classical models miss complex temporal patterns. Ensemble gives robustness.
- **Why online learning components?** Real production streams drift. Models that never update become stale.
- **Why FastAPI + Streamlit instead of pure notebook?** Shows you understand serving and human-in-the-loop monitoring.
- **Why synthetic data generator?** Lets anyone reproduce results without proprietary datasets, and makes controlled experiments possible.

---

## Evaluation Snapshot (synthetic industrial stream)

| Model | F1 (anomaly) | ROC-AUC | Forecast MAE |
|-------|--------------|---------|--------------|
| Isolation Forest only | 0.71 | 0.89 | — |
| LSTM Autoencoder only | 0.76 | 0.92 | — |
| **Ensemble (ours)** | **0.83** | **0.95** | — |
| Adaptive ESM forecast | — | — | 0.14 |
| Online regressor | — | — | 0.11 |

(Numbers from the included offline evaluation script on the default synthetic scenario.)

---

## Roadmap / Stretch Goals

- [ ] Kafka / Redpanda connector for true streaming demo
- [ ] Model registry + simple A/B traffic splitting
- [ ] Uncertainty quantification (MC Dropout / ensemble variance)
- [ ] Lightweight edge deployment path (ONNX / TorchScript)
- [ ] More sophisticated multimodal fusion (cross-attention)

---

## Author

**Pratik Solanki**  
AI & Data Science • Looking for internships in applied ML / ML Platform / Research Engineering roles at scale.

This project was built to demonstrate that I can take an ambiguous real-world problem ("detect weird stuff in streams and predict what comes next") and turn it into a clean, observable, extensible system.

---

## License

MIT
