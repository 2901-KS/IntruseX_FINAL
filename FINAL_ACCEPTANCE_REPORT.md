# Acceptance and Reproducibility Report — Active 10-D Pipeline

## Authoritative active pipeline
The active FastAPI runtime loads the grouped-run 10-feature preprocessing, attack detector, calibrated stage detector, low-rate regressor, and Markov/Weibull configuration from `artifacts/1ce/`. `stage_detector_improved.joblib` is the production stage artifact; `stage_detector.joblib` is emitted as a compatibility artifact.

## Dataset and leakage-safe split
- Dataset: `dataset_all.csv`; SHA-256: `f262e75219d180198260009cfc2d2fe2cf2d8b74cd8a4717e5fa4675429a75de`
- Rows: 92,631; usable S0–S4 rows: 84,485; T boundary rows: 8,146
- Runs: [1, 2, 3, 4, 5, 6, 7, 8, 9]; nodes: G, H, I; episodes: [0, 1, 2, 3, 4, 5, 6]
- Train runs: [1, 2, 3, 4, 5, 6]; validation runs: [7]; test runs: [8, 9]
- Imputation, scaling, candidate selection and temperature calibration use training/validation only; test runs remain held out.

## Attack detection — held-out test
- Selected model: Random Forest
- Precision: 0.9825; recall: 0.7092; F1: 0.8238
- ROC-AUC: 0.8953; PR-AUC: 0.8151; test rows: 18,809

## Stage classification — freshly rebuilt ExtraTrees
- Validation-selected model: ExtraTrees balanced
- Validation macro-F1: 0.5072; temperature: 0.6802
- Held-out test accuracy: 0.6657; macro-F1: 0.4932; balanced accuracy: 0.4294
- Per-stage precision / recall / F1 / support:
  - S0: 0.6316 / 0.9767 / 0.7671 / 1290
  - S1: 0.3488 / 0.0482 / 0.0847 / 311
  - S2: 0.9904 / 0.3301 / 0.4952 / 312
  - S3: 0.9286 / 0.3333 / 0.4906 / 195
  - S4: 1.0000 / 0.4583 / 0.6286 / 192

S1 recall is 0.0482 (4.82%), so S1 detection remains a critical research gap. Overall macro-F1 is reported from the exact clean rebuild and is not mixed with metrics from earlier artifact versions.

## Reproducible artifact build
From the project root, the following command now works without extra arguments:

```bash
python build_new_models.py
```

It defaults to `data/raw/dataset_all.csv` and `artifacts/1ce/`, and regenerates:
- `preprocessing.joblib` including the scaled training median used by local counterfactual explanations
- `attack_detector.joblib`, attack baselines, and `attack_model_comparison.json`
- `stage_detector_improved.joblib` (the exact API-loaded artifact) and compatibility `stage_detector.joblib`
- `stage_model_comparison.json`
- `low_rate_intensity_regressor.joblib`
- `markov_model.json` including constrained `allowed_transitions`, transition matrix/counts, and training-only Weibull parameters
- `metrics.json`

Clean rebuild was executed successfully on the supplied dataset. The build exit code was 0.

## Production transition validation
- Allowed directed edges: 16/25; disallowed edges: 9.
- The allowed graph supports self-transitions, adjacent stage movement, and recovery to S0; arbitrary jumps such as S0→S4 and S4→S1 are rejected.
- SessionManager distinguishes `None` (use defaults) from an explicitly supplied edge list, so the production artifact graph is applied exactly.

## Next-stage evaluation
- Target: next observed row in the same run/node/episode; median observation interval: 1.0 s.
- Markov overall accuracy: 0.9797; macro-F1: 0.9706.
- Actual stage-change rows: 381; Markov transition-only accuracy: 0.0000; transition-only macro-F1: 0.0000.
- Overall one-step accuracy is persistence-dominated and must not be represented as accurate transition forecasting.
- Feature-weighted Semi-Markov exploratory baseline: accuracy 0.1778; macro-F1 0.2128; transition-only accuracy 0.3018.

## Duration model
- The active API uses Weibull parameters fitted from completed training-run sojourns only; terminal episode segments are excluded as right-censored.
- The API estimates conditional residual life from `stage_elapsed_seconds`. Held-out survival calibration, censoring-aware error analysis, and operational reliability remain open.

## Dashboard temporal input
- The dashboard now creates 16 chronological observation rows by default, supports adding/removing rows, and submits the complete ordered history.
- It refuses to run with fewer than 16 rows. Values are user-entered; the dashboard does not synthesize repeated observations.

## V7 centralized label-granularity investigation and pooled experiment

The V7 audit (`scripts/audit_stage_label_granularity.py`; `reports/stage_label_granularity_audit.json`) found that `stage` is a network-level label repeated on node-level rows. During S1, only node G is marked as the attacker in the audit metadata while H and I are honest. This creates a target/granularity mismatch for a per-node stage classifier and is a plausible contributor to S1→S0 errors. These metadata fields are used for diagnosis only and are never model inputs.

The pooled model is a **separate offline research experiment**, not the production classifier and not integrated into the live API. `scripts/evaluate_network_pooled_stage.py` now compares six aggregation methods (`mean`, `median`, `max_abs`, `max`, `min`, and `attack_sensitive`) with two candidate classifiers (balanced ExtraTrees and balanced Random Forest). The attacker-sensitive method selects the complete node signature with the highest positive-class probability from the frozen, training-built ten-feature attack detector; it does not use `node_role`, `attack_label`, or other metadata. Every aggregation remains exactly ten-dimensional and uses the training-fitted imputer/scaler.

- Split: train runs 1–6; validation run 7; held-out test runs 8–9.
- Temporal windows: 16 timestamps, stride 1 (every eligible timestamp), reset at each run/episode.
- Selection: validation macro-F1; ties broken by S1 recall, then balanced accuracy. The held-out test is evaluated once after selection.
- Selected candidate: `max_abs` aggregation + balanced Random Forest.
- Validation: accuracy 89.69%, macro-F1 84.22%, balanced accuracy 83.61%; S1 recall 25.89% (support 282).
- Held-out test: accuracy 84.81%, macro-F1 81.76%, balanced accuracy 81.85%; S1 recall 19.14%, S1 F1 25.64% (support 810).
- Test windows: 6,116; all eligible test timestamps are included.

These are network-timestamp metrics and are not directly comparable to the production per-node classifier's S1 recall (4.82%), because the evaluation unit differs. The experiment's test windows overlap and are temporally dependent; run/episode-clustered uncertainty estimates remain desirable. The result supports further centralized research but does not justify promotion or API replacement. The full candidate table and confusion matrices are in `reports/network_pooled_stage_experiment.json`. The script does not materialize test windows until the run-7 winner is fixed, then evaluates the selected candidate once.

## Open research and deployment issues (updated V7 review)

The completed centralized experiment improves the diagnostic evidence, but it does not close the following issues:

1. **S1 detection — OPEN / HIGH PRIORITY.** Production per-node ExtraTrees S1 recall remains 4.82% (15/311). The offline network-timestamp pooled winner reaches 19.14% S1 recall (155/810; S1 F1 25.64%), meaning it still misses approximately 80.86% of S1 test windows. These are different evaluation units and must not be presented as a direct like-for-like improvement. Neither result supports a claim of reliable early-stage detection.
2. **Transition forecasting — OPEN / HIGH PRIORITY.** The learned next-observation classifier's transition-only macro-F1 is 13.73% on 357 held-out transition observations (accuracy 24.65%). It remains experimental and does not establish reliable progression prediction or lead time. The separate Markov transition-only accuracy of 0.00% is a different baseline and must not be conflated with the learned classifier result.
3. **Overlapping-window uncertainty — OPEN.** The pooled experiment evaluates 6,116 network-timestamp windows at stride 1. Adjacent 16-observation histories overlap, so observations are dependent. Add confidence intervals by resampling/grouping at the run/episode level; do not treat all windows as independent. Current point estimates remain the reproduced reported metrics.
4. **Production integration — INTENTIONALLY NOT PROMOTED.** The pooled winner remains an offline research model. The live API continues to use the production per-node `stage_detector_improved.joblib`; no pooled-model API integration or replacement is claimed. Promotion requires a separately justified operational design and validation, not merely higher pooled metrics.
5. **Duration model — OPEN.** Weibull residual-life estimates use training-only completed sojourns with terminal segments treated as right-censored, but held-out survival calibration, censoring-aware error, and interval coverage are not established.
6. **Adaptive thresholds — OPEN.** Operational calibration using independently verified feedback and false alerts per hour have not been established.
7. **Explainability — OPEN.** Local single-feature counterfactual effects are descriptive and are not SHAP values or validated causal explanations. Validated rule attribution and stage/transition/threshold explanations remain future work.
8. **Low-rate verification — OPEN.** The `r_mal` regression target is a proxy. Independent packet-level ground truth is required before claiming independent low-rate verification.
9. **Docker deployment — OPEN.** Docker Compose end-to-end execution with API, Prometheus, and Grafana has not been verified. Configuration presence is not deployment evidence.
10. **Verification-count discrepancy — REVIEWED.** This updated V7 package contains six test modules and the full suite was rerun here: **14 passed, 2 FastAPI deprecation warnings**. V8's reported 15-pass count included an additional pooling-contract test in that separate package; it is not evidence that a V7 test was silently removed. Keep each package's test count tied to its own test tree.

## Verification metadata

The latest full test suite reports **14 passed** (2 FastAPI `on_event` deprecation warnings). `python scripts/smoke_test.py` passed, and `python scripts/validate_active_dataset.py` passed with 92,631 rows, 36 columns, the exact ten-feature contract, and the recorded dataset SHA-256. Docker end-to-end execution remains untested because the Docker CLI is unavailable in this environment. See `PROVENANCE_AND_VERIFICATION.json`.

## Evidence files
- `artifacts/1ce/stage_model_comparison.json` — stage model metrics and per-class scores.
- `artifacts/1ce/next_stage_evaluation.json` — next-observation and transition-only evaluation.
- `artifacts/1ce/markov_model.json` — production transition graph and duration parameters.
- `CHANGELOG_REVIEW_FIXES.md` — exact changes and validation evidence.

## Authoritative dataset and feature contract
`data/raw/dataset_all.csv` is the sole source dataset for the active pipeline. It is the newly supplied `dataset_all(1).csv`, copied unchanged and identified by SHA-256 `f262e75219d180198260009cfc2d2fe2cf2d8b74cd8a4717e5fa4675429a75de`. The active feature vector is exactly `[NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI]`.

Earlier datasets, 14-feature definitions, checkpoints, and metrics are obsolete and must not be used or combined with current results. Historical archives are retained only for provenance; they are not executed, imported, used for feature extraction, or used to train/evaluate the active models. The active CSV replay path reads the ten supplied feature values. It is not a packet-level extractor. If live Mininet/Ryu feature generation is added later, it must be implemented from the authoritative ten-feature definitions and validated against synchronized observations; the archived legacy extractor is not a valid specification.

## Follow-up review: API temporal contract and learned next-observation stage model

### API history contract correction

`POST /predict` now rejects histories shorter than the model's 16-observation causal window at Pydantic request validation. The inference path no longer repeats the first observation to fabricate a sequence. The dashboard sends the complete ordered history and requires an explicit `stage_elapsed_seconds` value; this prevents the API from silently treating an omitted stage age as zero. The history list order is the caller's chronological contract (oldest to newest).

### Learned next-observation classifier (new follow-up experiment)

A separate causal next-observation classifier was trained using only the canonical ten features and the new dataset. It builds 16-row windows within each run/node/episode and predicts the stage of the next observed row. Model selection used validation transition-only macro-F1; the selected model was ExtraTrees. It is loaded by the active API and replaces Markov-only propagation for `predicted_next_stage`.

Held-out test results for the next-observation classifier:

- Earlier stride-8 sampled evaluation accuracy: 65.93% (40 held-out transitions; superseded by v6 transition-inclusive sampling)
- Earlier stride-8 sampled evaluation macro-F1: 47.79% (superseded by v6 transition-inclusive sampling)
- Balanced accuracy: 41.72%
- Transition observations: 40
- Transition-only accuracy: 15.00%
- Earlier stride-8 sampled transition-only macro-F1: 6.67% (superseded by v6 transition-inclusive sampling)

These results are weak. The learned model is an implemented baseline, not evidence that attack progression is reliably predicted. It is not a time-to-transition model and does not provide lead-time estimates. Compare `artifacts/1ce/next_stage_classifier_evaluation.json` and reproduce with `python scripts/train_next_stage.py`.

### Remaining research limitations (not marked complete)

- **S1 stage classification:** the V4 ExtraTrees result remains the current stage-classification baseline; S1 recall is still 4.82% on the held-out test set. The next-stage experiment does not improve or replace that stage classifier.
- **Transition prediction:** the learned next-observation model is now integrated, but transition-only macro-F1 is 6.67% in the earlier 40-transition sample; v6 now evaluates 357 held-out transitions and obtains 13.73% transition-only macro-F1. Further work is required before claiming reliable progression prediction.
- **Duration model:** Weibull parameters are available and API elapsed-stage input is now explicit, but held-out survival calibration, censoring-aware error, and interval coverage have not been established.
- **Adaptive threshold:** operational false alerts per hour and independently verified feedback are still missing.
- **XAI:** local single-feature counterfactual effects remain descriptive, not causal SHAP values. Rule attribution and stage/transition/threshold explanations need validation.
- **Low-rate verification:** the regressor remains a proxy trained against `r_mal`; independent packet-level ground truth is still required.
- **Deployment:** Docker Compose plus API, Prometheus, and Grafana end-to-end validation remains outstanding.

The active pipeline continues to use only `data/raw/dataset_all.csv` and the exact ten-feature contract `NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI`. The earlier dataset is not used for training, validation, testing, or active model generation.


## v6 research-validation addendum (2026-12-04)

### S1/S0 diagnosis

`reports/stage_failure_analysis.json` evaluates marginal S0/S1 feature separability using training runs only. Standardized mean differences are small for every feature (absolute range approximately 0.02–0.12), indicating that no single approved feature cleanly separates S1 from S0. This is consistent with the observed held-out S1-to-S0 confusion (293 cases). It does not establish that the ten-feature multivariate temporal signal is intrinsically insufficient; label-boundary review and temporal ablation remain necessary. No synthetic observations or test-set resampling were used.

### Transition evaluation correction

The earlier next-stage experiment sampled windows every eight rows, which left only 17 validation and 40 test transitions. The v6 script now retains every observed stage-change target while subsampling persistence targets. Validation contains 156 transitions; held-out test contains 357. The selected ExtraTrees model obtains test transition-only accuracy 24.65% and transition-only macro-F1 13.73%. Overall accuracy is 60.80% and overall macro-F1 is 41.93% under the transition-inclusive sampling scheme. These are not directly comparable to the earlier evaluation because the sampling distribution changed. Transition prediction remains weak and is not validated as reliable progression prediction.

### API and documentation contract

The API enforces at least 16 chronological observations and requires `stage_elapsed_seconds`. README and build manifest now identify `stage_detector_improved.joblib` and `next_stage_classifier.joblib` as active API artifacts; Markov is described as a baseline.

### Remaining validation

Held-out Weibull survival calibration, prediction-interval coverage, independently verified adaptive-threshold feedback, false alerts per hour, independent low-rate ground truth, and Docker Compose end-to-end verification remain outstanding.

## v7 S1 label-granularity investigation (2026-12-04)

### Finding: network-level target, node-level observations

The authoritative CSV stores three node observations (G/H/I) for most `(run_id, episode, t_rel)` timestamps, while `stage` is shared across those nodes and represents the network stage. In S1, G is `node_role=attacker` with `attack_label=1`; H and I are `node_role=honest` with `attack_label=0`. The S1 subset contains 8,420 rows: G 2,805, H 2,813, I 2,802. G's S1 attack-label positive rate is 100%; H and I are 0%.

This means the current per-node stage classifier is trained to predict the same network-wide S1 label from two honest-node feature vectors as well as the attacker-node vector. Honest nodes may correctly retain normal-looking local signatures while the network is in S1. This target/observation granularity mismatch is a strong candidate explanation for S1-to-S0 confusion, in addition to the small marginal S0/S1 feature differences. The audit is saved in `reports/stage_label_granularity_audit.json` and can be reproduced with `python scripts/audit_stage_label_granularity.py`.

### Centralized aggregation experiment (diagnostic only)

An exploratory model pools the same ten feature values by arithmetic mean across nodes at each timestamp, then trains on causal 16-observation histories. It uses the existing run split (runs 1–6 train, 7 validation, 8–9 test), training-fitted imputation/scaling, and no metadata inputs. Held-out test results: accuracy 85.18%, macro-F1 80.93%, balanced accuracy 81.65%. S1 precision 47.22%, recall 16.04%, F1 23.94% (support 106). The pooled unit is one network timestamp rather than three node rows, so its support and metrics must not be directly compared as if they were the same evaluation unit as the per-node baseline. It still misses 85 of 106 S1 test windows and does not solve S1. Full results: `reports/network_pooled_stage_experiment.json`; reproduce with `python scripts/evaluate_network_pooled_stage.py`.

### Production decision

The production per-node model and API remain unchanged. The pooled experiment is not promoted because S1 recall remains inadequate and mean pooling may dilute a single compromised node. The next valid experiment should compare alternative centralized pooling rules or a node-set model using only the same ten approved feature values, selected on validation runs and evaluated once on held-out runs. `node_role`, `attack_label`, `network_stage`, and other metadata must not become model inputs. The authoritative dataset and ten-feature contract remain unchanged.


## Updated research-priority work (V7 issue follow-up)

- Added `scripts/cluster_bootstrap_pooled.py`. The pooled evaluator exports
  `reports/network_pooled_test_predictions.csv` with run/episode cluster IDs.
  A 2,000-replicate cluster bootstrap was executed across 10 run/episode clusters:
  macro-F1 95% CI 0.8000–0.8350; S1 recall 95% CI 0.1276–0.2680.
  These are exploratory intervals: only two held-out runs (8–9) are represented,
  with episodes nested within runs. They are not population-level guarantees.
- Added and executed `scripts/evaluate_weibull_survival.py`. It fits Weibull
  distributions from completed sojourns in runs 1–6 and evaluates runs 8–9 with
  right-censored final episode segments. The report is
  `reports/weibull_heldout_survival_audit.json`. It shows stage-specific
  calibration deviations; this is a diagnostic, not proof of calibrated survival.
- Corrected `docs/XAI.md`: active API single-feature median-replacement deltas are
  counterfactual sensitivity indicators, not SHAP values or causal explanations.
- Adaptive threshold feedback remains unverified independently: `/feedback`
  accepts caller-reported `prediction_correct`, which is not an independent
  adjudication channel. False alerts/hour cannot be derived from row-level metrics
  without time-stamped operational alerts and verified benign intervals.
- Independent packet-level low-rate ground truth is not present in the supplied
  dataset; no packet-level verification claim is made.
- Docker deployment files remain included for the user to run locally. Docker
  Compose end-to-end execution is not claimed as verified.

### User-managed deployment
`Dockerfile`, `docker-compose.yml`, Prometheus configuration, Grafana provisioning
and dashboard files are retained. The user will execute the deployment locally.


## Verification of this research update

- `pytest -q`: **14 passed**, with 2 existing FastAPI `on_event` deprecation warnings.
- `python scripts/smoke_test.py`: passed.
- `python scripts/validate_active_dataset.py`: passed; 92,631 rows, 36 columns,
  exact ten-feature contract and authoritative dataset SHA-256.
- `python scripts/evaluate_network_pooled_stage.py`: rerun successfully; selected
  max-absolute pooling + balanced Random Forest and reproduced the V7 held-out
  metrics on 6,116 windows.
- `python scripts/cluster_bootstrap_pooled.py`: executed successfully (2,000
  replicates, 10 run/episode clusters).
- `python scripts/evaluate_weibull_survival.py`: executed successfully.
- Python compile check: passed.
- ZIP integrity: passed.
- Docker Compose was not executed; Docker deployment code is retained for the
  user to run locally.

---

## Final integration update (SHAP/LIME, Markov, Persona, Trust)

The active API now integrates the following additional runtime components:

- **Markov next-stage prediction:** the primary next-stage posterior is `p_t @ T`,
  where `p_t` is the calibrated five-state stage posterior and `T` is the trained
  5x5 transition matrix. Runtime checks matrix shape, finiteness, non-negativity,
  non-empty rows, row normalization and the artifact's allowed-transition support.
  `/markov` exposes the active matrix. The feature-conditioned next-stage model is
  returned separately for comparison. This is a genuine first-order Markov
  posterior, not a guarantee of future progression. Held-out transition forecasting
  remains a research limitation recorded in provenance.
- **SHAP and LIME:** `POST /explain` runs SHAP TreeExplainer and LIME tabular
  local-surrogate explanations for the active RandomForest attack detector. The
  background is sampled deterministically from actual training runs 1–6 and
  transformed with the saved preprocessor. XAI is on-demand, not invoked for every
  one of the 90k+ batch predictions. In environments where the `lime` package is
  unavailable, the API uses a tested built-in LIME-compatible weighted local linear
  surrogate; the official package is declared in `requirements.txt` and is used when
  installed. These explain attack probability only, not stage/Markov/risk, and are
  not causal explanations.
- **Persona registry:** node-level descriptive personas are updated from current
  model stage posteriors and exposed through `/personas` and the `/predict` response.
- **Trust manager:** a bounded EWMA evidence indicator is updated from attack
  probability, uncertainty, drift and alert status, and exposed through `/trust`
  and the `/predict` response. It is not cryptographic identity verification or
  ground-truth trust.
- **Bulk inference efficiency:** sklearn tree estimators are set to one worker to
  avoid joblib parallel-worker warning spam/oversubscription. Per-observation
  counterfactual model calls were removed from the batch hot path. `/predict`
  exposes global model importance, clearly labelled as global; local SHAP/LIME is
  explicitly requested through `/explain`.

Verification performed in this build environment: Python compileall passed; API
smoke test passed; full pytest suite passed (21 tests); SHAP endpoint executed
successfully; SHAP+LIME endpoint executed successfully using the built-in LIME
fallback because the package index was unreachable in this environment. Docker
image build and end-to-end Compose ingestion were not run here, so they are not
claimed as verified.

**Known project-level caveats retained deliberately:** the dataset stage taxonomy
(S1 stealth/isolated dropping; S2 intermittent/bursty; S3 selective/structured;
S4 persistent structured degradation) differs from the capstone report's lifecycle
wording (S1 route attraction; S2 low-rate; S3 intermittent; S4 dominant). The
trained model and transition matrix have not been silently relabelled. Also, this
batch dashboard consumes the authoritative CSV; archived Mininet/Ryu generator
code is not an active live SDN telemetry source in this Compose stack. See
`docs/STAGE_MAPPING.md`, `docs/ARCHITECTURE.md`, and `docs/XAI.md`.
