# IntruSex-BH — Low-Rate Blackhole Detection using a 10-D Behavioral Signature

This project implements the research workflow in `Behavioral_Signature_Low_Rate_Blackhole_SDN_Report_Final.pdf` using the newly supplied `dataset_all(1).csv`.

## Active pipeline

`SDN observations → [NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI] → attack probability → low-rate intensity verification → S0–S4 current-stage posterior → learned next-observation stage classifier (Markov baseline retained)`

- Exactly ten canonical behavioral features are accepted, in the fixed order above.
- `S0` is normal/no-fault. `S1`–`S4` are attack behavior stages. `T` is a transition-boundary record and is excluded from stage classification.
- The active split holds out complete runs: runs 1–6 train, run 7 validates, and runs 8–9 test. No run appears in more than one partition.
- Imputation and standardization are fitted only on training runs.
- `r_mal` is used only as the supervised target of the separate malicious-intensity regressor. It is never an input feature to attack or stage inference.
- The Markov transition matrix is learned from training-run stage sequences.

## New-dataset training results

See `reports/FINAL_EXPERIMENT_REPORT.md` and `artifacts/1ce/metrics.json` for complete metrics, confusion matrices, split information, feature importance, and low-rate regression evaluation. Metrics are for unseen-run testing (runs 8–9), not random row splits.

## Quick start

Python 3.10+ recommended.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

### Retrain from the supplied dataset

```bash
python build_new_models.py
```

### Start the API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

- `GET /health` — model and feature contract
- `GET /model` — model metadata and decision threshold
- `POST /predict` — prediction from a chronological `history` array of ten-feature records
- `GET /dashboard` — browser-based temporal dashboard (16 chronological observations by default)
- `GET /sessions` and `GET /sessions/{session_id}` — temporal session summaries
- `GET /metrics` — Prometheus metrics

Example request (builds a real 16-row history from the authoritative CSV; do not send a single row):

```python
import pandas as pd
import requests

features = ["NFD", "DSPI", "FTER", "SRLD", "IDTI", "MSB", "MLTD", "FSMI", "CFDI", "CDDI"]
df = pd.read_csv("data/raw/dataset_all.csv")
# Choose 16 consecutive rows from ONE run/node/episode, in chronological order.
g = df[(df.run_id == 8) & (df.node_id == "G") & (df.episode == 0)].sort_values("t_rel")
history = g[features].tail(16).to_dict(orient="records")
response = requests.post("http://127.0.0.1:8000/predict", json={
    "node_id": "G",
    "history": history,
    "stage_elapsed_seconds": 5.0
})
print(response.status_code, response.json())
```

The API rejects histories shorter than 16 real chronological observations. It uses the latest 16 observations for causal stage inference and requires `stage_elapsed_seconds`. The dashboard enforces the same contract and submits rows oldest-to-newest; it does not fabricate history. The attack classifier uses the latest signature vector. A one-observation request is invalid.

## Main artifacts

- `artifacts/1ce/preprocessing.joblib` — training-only imputer/scaler
- `artifacts/1ce/attack_detector.joblib` — validation-selected attack detector
- `artifacts/1ce/attack_*.joblib` — baseline models
- `artifacts/1ce/stage_detector_improved.joblib` — API-loaded validation-selected calibrated ExtraTrees causal S0–S4 model
- `artifacts/1ce/next_stage_classifier.joblib` — API-loaded causal next-observed-stage classifier; transition-only performance remains weak
- `artifacts/1ce/markov_model.json` — empirical training-only transition matrix, allowed transitions, and Weibull sojourn parameters
- `artifacts/1ce/low_rate_intensity_regressor.joblib` — supervised `r_mal` estimator
- `artifacts/1ce/metrics.json` — final evaluation and dataset provenance

## Important research limitations

1. The low-rate ceiling of 0.05 is shown as an illustrative value in the supplied PDF. It is stored as a configurable reference, not claimed as a universal or empirically validated operating boundary. Validate it against the attack-generation design before making a definitive low-rate claim.
2. Stage classification is materially weaker than attack detection, especially for S1. See per-class metrics in the report; do not hide this limitation.
3. The supplied CSV does not contain link utilization, queue occupancy, delay, or arrival-rate telemetry. Therefore a fully independent congestion-context model and the required conventional-telemetry-versus-signature-versus-hybrid comparison cannot be honestly completed from this file alone. CDDI is used as supplied; additional synchronized telemetry is needed for the full contextual comparison.
4. The current-stage model reports the S0–S4 posterior. The active API uses `next_stage_classifier.joblib` for a one-step next-observed-stage posterior. The empirical Markov model remains a baseline; neither model establishes a guaranteed future transition time.
5. `LAST.zip` is included byte-for-byte unchanged under `external/`. It is the original Mininet dataset-generation implementation and has not been edited.

## Tests and data validation

```bash
python scripts/validate_active_dataset.py
pytest -q
python scripts/smoke_test.py
```

The API intentionally rejects legacy feature keys and requests missing any canonical feature.

## Applied review fixes

- Active pipeline is explicitly the grouped-run 10-D ensemble; RED-SDS is legacy/experimental.
- Stage candidates (balanced Random Forest, balanced ExtraTrees, histogram gradient boosting) are compared on validation macro-F1; calibrated ExtraTrees is selected. S1 remains weak and is reported per class.
- Session keys include node identity; unsupported stage jumps are flagged and recovery to S0 is explicit.
- Risk now includes normalized stage-posterior entropy. Adaptive thresholds are bounded and reliability/drift-aware.
- Alert explanations use local single-feature counterfactual effects, not global importance alone; these are model explanations, not causal claims.
- `/ready` is implemented and matches Docker health checks. Dashboard now shows live inference, stage posterior, risk, next-stage reasoning and local feature effects.
- Active duration inference uses training-only Weibull sojourn fits. The legacy RED-SDS duration head is not the production model.
- See `FINAL_ACCEPTANCE_REPORT.md` for limitations: S1 recall, transition evaluation, adaptive reliability calibration, independent low-rate verification, and actual Docker runtime validation remain open.


### Reproducible rebuild and production transitions

Run `python build_new_models.py` from the project root with no arguments. It regenerates every artifact loaded by the API, including `stage_detector_improved.joblib`, `stage_model_comparison.json`, and the Markov transition graph plus training-only Weibull duration parameters. The Markov graph permits 16 declared transitions rather than all 25 possible S0–S4 pairs; see `FINAL_ACCEPTANCE_REPORT.md` for the explicit rules and validation results.

### Authoritative data and feature contract
`data/raw/dataset_all.csv` (copied unchanged from the newly supplied `dataset_all(1).csv`) is the **only authoritative dataset**. The only accepted model inputs are the ten features in `data/schema.py`, in their declared order: `NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI`. No earlier dataset, legacy 14-feature schema, old checkpoint, or old feature extractor may be used for training, validation, testing, inference, or reported metrics.

The archived Mininet/Ryu ZIPs are retained only as historical source archives and are not an active data source or feature definition. `scripts/stream_ryu.py` replays rows from the authoritative new CSV; it does not calculate packet-level features. Any future live extractor must be newly implemented against the ten-feature definitions and validated independently. Do not adapt the final schema to match an older generator.

### Temporal next-stage model

The active API requires at least 16 real chronological observations and a supplied `stage_elapsed_seconds` value. It uses the learned causal next-observation classifier in `artifacts/1ce/next_stage_classifier.joblib` for `predicted_next_stage`. Rebuild/evaluate it with `python scripts/train_next_stage.py`. See `artifacts/1ce/next_stage_classifier_evaluation.json`; transition-only performance is currently weak and must not be represented as validated attack-progression prediction.


### v6 research validation update

`python scripts/analyze_stage_failures.py` produces `reports/stage_failure_analysis.json`. It computes S0/S1 marginal feature separability on training runs only and reports the frozen held-out confusion matrix for context. The standardized mean differences are small across all ten features (absolute values approximately 0.02–0.12), consistent with substantial S0/S1 overlap; this is evidence of weak marginal separation, not proof that multivariate or temporal separation is impossible.

`python scripts/train_next_stage.py` retains every true stage-change observation and subsamples only persistence observations (default stride 8). Model selection is performed on validation transition-only macro-F1. The latest held-out evaluation contains 357 transitions and obtains 24.65% transition-only accuracy and 13.73% transition-only macro-F1. Because the sampling/evaluation unit changed, these metrics are not directly comparable to the earlier stride-8-all-observations experiment (40 test transitions). Progression prediction remains experimental and is not validated for operational use.

### S1 stage-label granularity finding

The current CSV repeats the network-level `stage` label across G/H/I node observations. In S1, only G is marked as the attacker (`attack_label=1`); H and I are honest (`attack_label=0`). This makes per-node prediction of a network-level stage an inconsistent target for honest-node observations and is a likely contributor to S1→S0 errors. These metadata fields are diagnostic only and are never model inputs. See `reports/stage_label_granularity_audit.json`.

The completed V7 offline centralized comparison evaluates six aggregations (mean, median, max-absolute, max, min, attack-sensitive) and balanced ExtraTrees / Random Forest candidates. Run 7 selects max-absolute pooling + balanced Random Forest; runs 8–9 are held out and evaluated once. On 6,116 network-timestamp windows, test accuracy is 84.81%, macro-F1 81.76%, balanced accuracy 81.85%, and S1 recall 19.14% (S1 F1 25.64%). Histories use 16 timestamps at stride 1. The pooled result is diagnostic/research-only and is not directly comparable to the production per-node model's 4.82% S1 recall. It does not replace or integrate into the live API, which continues to load `stage_detector_improved.joblib`. Overlapping-window dependence means run/episode-clustered uncertainty estimates remain open. Reproduce with `python scripts/audit_stage_label_granularity.py` and `python scripts/evaluate_network_pooled_stage.py`.


### V7 centralized stage-label investigation (research only)

The V7 audit found that stage labels are network-level but repeated on each node row; in S1, only G is attacker-marked while H and I are honest. This is a likely target-granularity mismatch for per-node stage classification. `node_role` and `attack_label` are diagnostic metadata only and are not model inputs.

A separate offline pooled experiment compares mean, median, max-absolute, max, min, and attack-detector-guided attacker-sensitive aggregation, with balanced ExtraTrees and Random Forest candidates. Selection uses run 7 validation macro-F1 (then S1 recall and balanced accuracy); runs 8–9 are held out and evaluated once. It uses 16-timestamp causal windows at stride 1, so every eligible timestamp is evaluated. The selected experimental candidate is max-absolute pooling + balanced Random Forest (test macro-F1 81.76%, S1 recall 19.14% on the network-timestamp unit). This does **not** replace or integrate with the production per-node model; the live API continues loading `stage_detector_improved.joblib`. Because the pooled and production evaluation units differ, their S1 recall values are not directly comparable. See `FINAL_ACCEPTANCE_REPORT.md` and `reports/network_pooled_stage_experiment.json`.

Reproduce the offline comparison with:

```bash
python scripts/evaluate_network_pooled_stage.py
```

### Current open issues (updated V7 review)

See `docs/OPEN_RESEARCH_ISSUES.md` for the current status of S1 detection, transition forecasting, clustered uncertainty, intentional non-promotion of the pooled model, Weibull calibration, adaptive-threshold feedback / false alerts per hour, validated XAI, packet-level low-rate ground truth, and Docker Compose verification. The pooled model remains offline research; the active API model is unchanged.


## Research validation utilities (updated V7)

The pooled network-timestamp experiment remains separate from the live API. To
recreate its held-out predictions and then calculate run/episode-clustered
uncertainty intervals:

```bash
python scripts/evaluate_network_pooled_stage.py
python scripts/cluster_bootstrap_pooled.py
```

The bootstrap resamples run/episode clusters rather than individual overlapping
windows. Because the held-out test set contains only runs 8–9, the resulting
intervals are exploratory and do not represent broad population-level uncertainty.

To run the first held-out, censoring-aware Weibull survival diagnostic:

```bash
python scripts/evaluate_weibull_survival.py
```

Results are written to `reports/weibull_heldout_survival_audit.json`. The scripts
use the authoritative `data/raw/dataset_all.csv` and training-only artifacts.

Docker deployment support is retained. Run `docker compose up --build` from the
project root when ready; Docker execution is user-managed and has not been
independently verified in this package.
