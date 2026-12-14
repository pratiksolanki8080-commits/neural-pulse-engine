# Decision Log

## ADR-001: Hybrid classical + deep anomaly models

**Status:** Accepted  

**Context:** Pure Isolation Forest is fast and robust on tabular features but weak on complex temporal patterns. Pure deep sequence models need more data and are slower to adapt.

**Decision:** Use both. Isolation Forest on engineered window features + LSTM autoencoder on raw sequential windows. Fuse normalized scores with configurable weights.

**Consequences:** Slightly higher code complexity and training time; much better robustness across different anomaly types.

---

## ADR-002: Online / adaptive forecasting component

**Status:** Accepted  

**Context:** Batch-trained forecasters go stale under concept drift. Internship-level projects rarely show online learning.

**Decision:** Include Adaptive Exponential Smoothing (and a River-based online regressor) that update on every point. Feed residual into the explanation payload.

**Consequences:** Demonstrates awareness of production realities (drift, continuous learning).

---

## ADR-003: Synthetic data generator as first-class citizen

**Status:** Accepted  

**Context:** Real industrial datasets are proprietary. Recruiters still want reproducible numbers.

**Decision:** Ship a high-quality synthetic stream generator with controllable anomaly rate, noise, and planted point + collective anomalies. All public metrics come from this.

**Consequences:** Easy onboarding, controlled experiments, no data licensing issues.

---

## ADR-004: FastAPI + Streamlit instead of notebook-only

**Status:** Accepted  

**Context:** Notebooks are great for exploration but signal "student project". Serving + monitoring signals "I understand the full loop".

**Decision:** Provide both a REST API and a lightweight dashboard. Notebooks remain for analysis only.

---

## ADR-005: Config-driven everything

**Status:** Accepted  

**Context:** Hard-coded hyperparameters make demos brittle and hide design choices.

**Decision:** Central YAML + Pydantic models. Same config object used by training, API, and dashboard.
