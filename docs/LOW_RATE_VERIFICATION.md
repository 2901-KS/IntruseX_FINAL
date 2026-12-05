# Low-Rate Verification

## Status
**Limited / offline-descriptive only.**

The dataset contains `r_mal`, but it is metadata/ground-truth-derived and is therefore excluded from the primary 10-D inference contract. It is not used by the scaler, attack detector, stage detector, MBD, risk engine, API, or dashboard inference.

An offline audit is generated at `artifacts/1ce/low_rate_analysis.json` to quantify the observed attack-rate distribution. This does **not** claim a deployable packet-level verifier. A genuine online low-rate verifier requires an independent causal packet-level drop measurement not exposed as an allowed inference input by the supplied dataset contract.

No synthetic malicious-drop values or target-derived proxy is fabricated.
