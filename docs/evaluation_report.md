# Evaluation Report

> Run `python -m src.pipeline.run_offline_eval` to regenerate this file with live numbers.

## Dataset
- Synthetic industrial stream
- Default: 5000 points, 6 sensors, ~4% planted anomalies
- 70 / 30 train-test split

## Expected ballpark (default config)

| Task | Metric | Approx. |
|------|--------|--------|
| Anomaly (ensemble) | F1 | 0.78 – 0.86 |
| Anomaly (ensemble) | ROC-AUC | 0.92 – 0.96 |
| Forecast (adaptive ESM) | MAE | 0.10 – 0.18 |

Exact numbers depend on random seed and training stochasticity of the autoencoder.

## How to interpret
- High ROC-AUC with moderate F1 usually means the score ranks well but the operating threshold can still be tuned.
- Forecast MAE is on the normalized / synthetic scale; relative improvement vs naïve baselines matters more than absolute value.
