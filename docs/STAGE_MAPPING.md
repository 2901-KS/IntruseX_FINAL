# Stage Mapping

| Dataset value | Canonical state | Handling |
|---|---|---|
| S0 | S0 Normal / No Fault | Normal state; included in stage model |
| S1 | S1 Stealth / Isolated Dropping | Attack behavior stage |
| S2 | S2 Intermittent / Bursty Dropping | Attack behavior stage |
| S3 | S3 Selective / Structured Dropping | Attack behavior stage |
| S4 | S4 Persistent Structured Degradation | Attack behavior stage |
| T | Transition boundary | Excluded from S0–S4 stage training; never mapped to S5 |

The active stage detector is `artifacts/1ce/stage_detector_improved.joblib`. It uses only the ten canonical signature features and causal sequence summaries (current value, history mean, history standard deviation, change from history start, and slope). The active API next-stage model is `artifacts/1ce/next_stage_classifier.joblib`; the Markov transition matrix in `artifacts/1ce/markov_model.json` is retained as a training-run baseline.

The active whole-run split is runs 1–6 for training, run 7 for validation, and runs 8–9 for test. See `reports/FINAL_EXPERIMENT_REPORT.md` for per-stage test performance. S1 performance is currently weak and should not be represented as solved.
