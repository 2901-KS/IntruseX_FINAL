# Open Research Issues and Ownership — Updated V7

Docker deployment code is intentionally retained in the repository. The user will run
Docker Compose locally; deployment execution is therefore **user-managed**, not a
reason to remove or omit Docker files.

## Completed in this package
- V7 six-method pooling comparison and validation-selected max-absolute + balanced
  Random Forest result, kept offline and separate from production.
- Run/episode cluster-bootstrap utility executed on regenerated held-out predictions.
  The 2,000-replicate output is `reports/network_pooled_cluster_bootstrap.json`;
  interpretation and limitations are documented in
  `reports/CLUSTER_BOOTSTRAP_INTERPRETATION.md`.
- Held-out Weibull survival diagnostic executed on runs 8–9 using Weibull fits from
  completed training-run sojourns (runs 1–6). Results are in
  `reports/weibull_heldout_survival_audit.json`.

## Remaining research priorities

| Priority | Issue | Status | Evidence needed to close |
|---|---|---|---|
| 1 | S1 early-stage detection | OPEN / HIGH | Better recall on untouched runs with acceptable false positives; preserve network-timestamp vs node-row distinction |
| 2 | Transition forecasting | OPEN / HIGH | Transition-only metrics, lead-time analysis and run-held-out validation; current learned transition-only macro-F1 is 13.73% |
| 3 | Pooled-window uncertainty | COMPLETED / EXPLORATORY | 2,000-replicate run/episode cluster bootstrap executed; 10 run/episode clusters across runs 8–9. Macro-F1 95% CI: 0.8000–0.8350; S1 recall 95% CI: 0.1276–0.2680. Only two held-out runs, so intervals are not population-level guarantees |
| 4 | Weibull duration calibration | DIAGNOSTIC ADDED / OPEN | Review survival calibration curves across independent runs and use a larger external/held-out cohort; current test is a first censoring-aware diagnostic |
| 5 | Adaptive threshold calibration | OPEN | Independently adjudicated feedback with timestamps and alert outcomes; `/feedback` currently accepts caller-reported correctness and is not independent verification |
| 6 | False alerts per hour | OPEN | Time-stamped operational alert stream plus independently verified benign/attack intervals; row-level classification metrics cannot establish alerts/hour |
| 7 | Low-rate packet ground truth | BLOCKED BY DATA | Independent packet-level sent/received/drop counters or trace-derived ground truth; `r_mal` remains a proxy and is not an inference input |
| 8 | Validated explanations | OPEN | Compare explanations against known interventions/controlled feature perturbations or expert-labelled rationales; local counterfactual deltas are descriptive, not causal |

## Explicitly unchanged
- Exactly ten canonical features: NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI.
- Metadata such as `node_role`, `attack_label`, run identifiers and network-stage labels are not model inputs.
- Production API continues to use the existing per-node stage model.
- Centralized pooling remains an offline research experiment.
- Dockerfile, `docker-compose.yml`, Prometheus, Grafana and deployment scripts remain included.
