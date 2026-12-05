# Final Experiment Report — IntruSex-BH Behavioral Signature

## 1. Implementation scope

This implementation follows the supplied 14-page report's sequence: ten-feature behavioral signature, probabilistic attack detection, separate malicious-intensity/low-rate verification, current S0–S4 stage estimation, and Markov next-stage prediction. The PDF's illustrative values are not hard-coded as universal feature thresholds.

## 2. Dataset audit

| Item | Observed value |
|---|---:|
| Rows | 92,631 |
| Columns | 36 |
| Experimental runs | 9 |
| Nodes | G, H, I |
| Episodes | 0–6 |
| Normal labels | 77,352 |
| Attack labels | 15,279 |
| Canonical state rows S0–S4 | 84,485 |
| Transition boundary rows T | 8,146 |

The canonical input order is `NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI`. The dataset contains 450 missing IDTI values; imputation is fitted on training data only. `T` rows are excluded from the S0–S4 stage model and are not relabelled as a sixth state.

## 3. Leakage-safe split

Whole experimental runs are partitioned, rather than randomly splitting rows or putting observations from the same run in train and test:

| Partition | Run IDs | Purpose |
|---|---|---|
| Train | 1, 2, 3, 4, 5, 6 | Fit preprocessing and models |
| Validation | 7 | Select attack model and calibrate threshold |
| Test | 8, 9 | Final unseen-run evaluation |

The scaler and imputer are fitted only on runs 1–6. Validation and test are transformed using those fitted objects.

## 4. Attack detection

The attack detector is selected by validation F1 from Logistic Regression, Random Forest, Extra Trees, and Histogram Gradient Boosting. Random Forest was selected (validation F1 = 0.8853). Its threshold is selected on validation data (0.525), not on test labels.

**Held-out test results (18,809 observations):**

| Metric | Result |
|---|---:|
| Accuracy | 95.53% |
| Precision | 98.25% |
| Recall | 70.92% |
| F1 | 82.38% |
| Balanced accuracy | 85.35% |
| ROC-AUC | 89.53% |
| PR-AUC | 81.51% |
| MCC | 0.813 |

Confusion matrix (rows = true [Normal, Attack], columns = predicted [Normal, Attack]):

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| True Normal | 16,002 | 35 |
| True Attack | 806 | 1,966 |

The model has high precision but misses a material fraction of attacks (recall 70.92%). This trade-off must be considered when selecting an operational threshold.

## 5. Stage identification

The stage estimator uses causal sequence summaries from the ten standardized signature features: current value, history mean, history standard deviation, change from the start of the history, and linear slope. It predicts S0–S4; transition-boundary T records are excluded.

**Held-out test results (2,300 stage windows):**

| Metric | Result |
|---|---:|
| Accuracy | 66.52% |
| Macro F1 | 47.97% |
| Weighted F1 | 59.54% |
| Balanced accuracy | 42.12% |
| MCC | 0.423 |

Confusion matrix in class order S0, S1, S2, S3, S4:

```text
[[1272,  15,   0,   2,   1],
 [ 302,   6,   0,   3,   0],
 [ 209,   0, 103,   0,   0],
 [ 129,   0,   0,  66,   0],
 [ 109,   0,   0,   0,  83]]
```

**Important limitation:** S1 recall is very weak. The stage classifier is not yet reliable enough to claim accurate discrimination of all four attack stages. This is visible in the confusion matrix and macro-F1; it must not be hidden behind overall accuracy.

## 6. Low-rate intensity verification

A separate `HistGradientBoostingRegressor` estimates `r_mal` from the ten signature features. `r_mal` is a supervised target only and is not included in the attack detector or stage detector inputs. Held-out attack-row results:

- Test MAE: 0.00119
- Test R²: 0.99991
- Attack rows evaluated: 2,772

The very high R² suggests `r_mal` is strongly encoded in, or mathematically coupled to, the supplied signature. This should be independently audited against the generator's feature formulas before being interpreted as independent evidence of malicious intensity.

The report's 5% low-rate ceiling is illustrative. This implementation records 0.05 as a configurable reference only. It is **not** claimed as a universally validated boundary. Final classification as low-rate must be confirmed against the attack-generation design and its defined rate envelope.

## 7. Markov next-stage prediction

A smoothed 5×5 transition matrix is learned from ordered stage sequences in training runs only. The API propagates the current stage posterior through this matrix:

`P(S[t+1]) = P(S[t]) × T`

The complete learned matrix and stage-duration summaries are in `artifacts/1ce/markov_model.json`. These are estimated from the supplied training runs, not copied from the PDF's illustrative transition matrix.

## 8. Explainability and ablation

The selected attack model's training feature importance and held-out permutation importance are saved in `artifacts/1ce/metrics.json` and `artifacts/1ce/ablation_and_importance.json`. The current tree model relies strongly on NFD, with SRLD the next most influential feature. This concentration deserves scrutiny.

A leave-one-feature-out Logistic Regression ablation is included. Full-signature test F1 was 0.8061. The ablation values are recorded in `ablation_and_importance.json`; some removals slightly improve F1, indicating redundancy/noise and motivating further feature-level study. These are diagnostic experiments, not proof that every feature is independently useful.

## 9. Requirements not fully measurable from this CSV

The supplied dataset does not include synchronized link utilization, queue occupancy, delay, or arrival-rate fields. Consequently, this dataset alone cannot support a fully independent congestion-context model or a fair conventional-network-telemetry vs behavioral-signature vs hybrid comparison requested as a later research experiment in the PDF. CDDI is accepted as part of the supplied signature, but the underlying contextual telemetry is not available as independent columns here.

## 10. Runtime and verification

The FastAPI service loads only the newly trained preprocessing, attack, stage, low-rate-intensity, and Markov artifacts. It enforces the ten-feature contract and rejects legacy feature keys. The dashboard, health, model, predict, sessions, and Prometheus metrics endpoints are retained.

Verification completed:

- `pytest -q`: 6 passed.
- API health: HTTP 200.
- API prediction smoke test: HTTP 200.
- Dashboard: HTTP 200.
- Legacy feature rejection: HTTP 422.

## 11. Research conclusion

The new dataset supports a useful unseen-run attack detector with F1 0.8238 and ROC-AUC 0.8953. Stage inference is materially weaker (macro-F1 0.4797), especially for S1. Low-rate intensity regression fits the supplied `r_mal` target extremely closely, but the target's relationship to the engineered features needs independent audit. The next experimental priorities are improving stage-label balance/quality, validating the low-rate ceiling against the generator, and collecting independent congestion telemetry for contextual validation and baseline comparisons.
