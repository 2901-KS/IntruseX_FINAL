# Active Detection Architecture (10-feature Behavioral Signature)

```text
Unmodified Mininet/Ryu generator (external/LAST.zip)
        |
        v
Synchronized per-window observations from data/raw/dataset_all.csv (authoritative new dataset; exact 10-feature vector)
        |
        v
A — Validation + training-only imputation/scaling
        |
        v
10-D Behavioral Signature:
NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI
        |
        +-------------------------------+
        |                               |
        v                               v
B — Attack probability             C — Causal stage features
(validation-selected classifier)  (16-observation history)
        |                               |
        v                               v
Low-rate intensity estimate       S0 / S1 / S2 / S3 / S4 posterior
(offline proxy; not independent)       |
        |                               v
        |                         D — Learned next-observation stage posterior
        |                         + Weibull residual sojourn estimate
        |                               |
        +---------------+---------------+
                        v
E — Risk score (includes posterior entropy uncertainty)
F — Reliability/drift-bounded adaptive threshold
G — Local counterfactual feature effects + transition narrative
C — Node-scoped session tracking + explicit transition validation
                        |
                        v
H — Monitoring dashboard / FastAPI / Prometheus / Grafana
```

## Authoritative model pipeline

The active API loads `preprocessing.joblib`, `attack_detector.joblib`,
`stage_detector_improved.joblib`, `low_rate_intensity_regressor.joblib`, and
`markov_model.json`. The validation-selected calibrated ExtraTrees stage model
is used by the API. `models/red_sds.py` and `train.py` are retained as legacy /
experimental research code and are not loaded by the active API. The classical
feature-weighted Semi-Markov implementation remains a comparison baseline.

## Data protocol

Runs 1–6 train, run 7 validates, and runs 8–9 test. Entire runs are held out.
S0 is normal; S1–S4 are attack regimes; T transition-boundary records are
excluded from stage classification. Preprocessing is fit only on training runs.

## Interpretation boundaries

The 10-D signature is the common representation, not a standalone decision.
Attack detection, low-rate proxy estimation, current-stage inference, next-stage
prediction, duration estimation, and risk scoring answer separate questions.
The low-rate regression target `r_mal` is not an input feature; because it is
derived from the same simulated experiment, its accuracy is not independent
packet-level verification. The 0.05 ceiling remains illustrative until
validated against the generator's packet-level ground truth.
