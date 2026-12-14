# Architecture

## Goals

Neural Pulse Engine is designed as a **research-to-production bridge**:

- Fast enough to demo and iterate
- Structured enough that a real team could extend it
- Explicit about trade-offs (documented in `decisions.md`)

## Components

### 1. Data Layer (`src/data/`)
- `synthetic.py` — controllable multivariate stream generator with point + collective anomalies
- `features.py` — streaming-friendly feature builder (rolling stats, lags, diffs, optional scaling)
- `ingestion.py` — helpers to turn dataframes into record iterators (simulates live stream)

### 2. Models (`src/models/`)
**Anomaly**
- Isolation Forest on flat window features (strong baseline, cheap)
- LSTM Autoencoder on sequential windows (captures temporal structure)
- Ensemble with score normalization + weighted fusion + quantile threshold

**Forecast**
- Adaptive Exponential Smoothing (fully online)
- Online linear regressor via River (placeholder for richer feature-based forecasting)

**Fusion**
- Turns raw scores + forecast residuals into a structured `DetectionResult`
  (severity, confidence, explanation payload)

### 3. Pipeline (`src/pipeline/`)
- `OnlinePulseEngine` maintains a rolling buffer, builds features on the fly,
  scores the latest window, updates the forecaster, and emits results.
- `run_offline_eval.py` trains on a train split, evaluates on held-out data,
  and writes a markdown report.

### 4. Serving
- **FastAPI** (`src/api/main.py`): `/health`, `/detect`, `/sensors`
- **Streamlit** (`src/dashboard/app.py`): interactive playback of a synthetic stream
  with live precision/recall and alert log

### 5. Config & Observability
- YAML configs validated by Pydantic models
- Structured logging
- Evaluation metrics module reusable by both offline and (future) online monitors

## Data Flow (online)

```
record → buffer → feature matrix → window → ensemble score
                                         ↘
                              forecast residual
                                         ↓
                              DetectionResult → API / dashboard
```

## Extension Points

| Want to add... | Where to touch |
|----------------|----------------|
| New sensor modality (text logs) | `features.py` + fusion explanation |
| Kafka consumer | new module under `src/data/` + thin adapter into `OnlinePulseEngine` |
| Different deep model | swap `AutoencoderDetector` implementation |
| Model registry | wrap ensemble load/save in `src/models/` |
| Alerting (Slack/PagerDuty) | post-process `DetectionResult` in API layer |
