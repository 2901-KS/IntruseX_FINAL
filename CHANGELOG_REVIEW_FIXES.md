# Review Fixes Applied — 2026-12-04

This is a patched copy of the previously generated implementation. The uploaded
original implementation and `LAST.zip` are retained as byte-identical archives
under `external/`; neither original archive was edited.

## Applied
- Resolved active-pipeline ambiguity: grouped-run 10-D API is authoritative;
  RED-SDS is retained as legacy/experimental code.
- Trained and compared balanced Random Forest, balanced ExtraTrees and
  histogram-gradient stage classifiers using run 7 validation macro-F1.
- Selected calibrated ExtraTrees stage detector; saved as
  `artifacts/1ce/stage_detector_improved.joblib`.
- Added S0–S4 per-class test precision/recall/F1 and feature distribution audit.
- Added held-out next-observation Markov and feature-weighted Semi-Markov
  comparison, including transition-only scores and explicit lead-time caveat.
- Integrated training-only Weibull sojourn parameters into active API duration
  estimate; RED-SDS neural duration head is not loaded by the active API.
- Fixed session keys to include node identity, added empirical transition
  validation, anomaly flags and explicit S0 recovery/deactivation.
- Integrated stage-posterior entropy into risk and bounded reliability/drift
  adaptive thresholding, with a feedback endpoint.
- Replaced global-only alert importance with local counterfactual feature
  effects and human-readable next-stage/risk explanations.
- Replaced basic form with a monitoring dashboard; added `/ready` to match
  Docker health checks and corrected artifact environment variables.
- Rewrote architecture, duration, README and acceptance documentation.

## Validation
- `pytest -q`: 9 passed.
- API smoke test: passed, including `/ready`, prediction output and feedback.
- ZIP integrity and embedded original archive hashes verified.
- Docker image/container execution was not performed in this environment.

## Still open (not misrepresented as complete)
- S1 is poorly separated from S0 by the supplied signature; its recall remains
  low even after validation-selected balanced model comparison.
- Markov one-step accuracy is persistence-dominated; transition-only Markov
  accuracy is 0.0 on the held-out stage-change subset.
- Feature-weighted Semi-Markov baseline remains exploratory and not selected
  for production.
- Time-to-transition lead-time forecasting and duration survival calibration
  remain unvalidated.
- Adaptive threshold reliability requires ongoing labelled feedback; false
  alerts/hour has not been established.
- Counterfactual feature perturbations are not SHAP causal explanations.
- Low-rate regression is not independent packet-level real-time verification.

## Follow-up fixes — reproducibility / transition graph / temporal dashboard / report sync

- `python build_new_models.py` now works with no arguments from the project root.
  It defaults to `data/raw/dataset_all.csv` and `artifacts/1ce/`.
- The builder now creates every active API artifact: the exact
  `stage_detector_improved.joblib` name, calibrated stage comparison JSON,
  preprocessing training median, attack/low-rate models, and the Markov file
  containing Weibull duration fits and explicit allowed transitions.
- The production Markov graph now contains 16 declared edges rather than all 25
  possible pairs. The session manager consumes this graph and correctly rejects
  unsupported transitions; an explicitly empty graph no longer silently falls
  back to defaults.
- The dashboard now starts with 16 chronological rows and sends the full history
  oldest-to-newest. It requires at least 16 rows and does not repeat one
  observation to simulate temporal context.
- The acceptance report and README were regenerated from the clean rebuild's
  metrics. The canonical clean-rebuild stage macro-F1 is 0.4932; S1 recall is
  0.0482. Earlier artifact-version metrics are not mixed into the current report.
- Verification: no-argument builder exit code 0; production artifact files
  checked; regression tests added for the generated transition graph and
  temporal dashboard; Docker runtime still not executed.
- Dashboard history cells start blank and all 160 feature values must be supplied before inference; no synthetic zero/repeated history is submitted.

## Live feature-equivalence audit
- Added `scripts/validate_live_feature_contract.py` to inspect the preserved generator's feature registry and collector output against the active 10-feature contract and dataset header.
- Added regression coverage proving the mismatch is detected rather than silently treated as a successful live integration.
- Replaced the legacy-generator comparison with an authoritative dataset validator. The newly supplied `dataset_all(1).csv` is the only source dataset, and exactly ten features are accepted. Earlier dataset artifacts are removed from the deliverable; historical source archives are provenance-only and are never executed or used.
- Confirmed the CSV contains all ten active columns, but the replay streamer reads those columns from CSV and does not calculate packet-level features.
- Live Mininet/Ryu execution was not possible because Docker, `mn`, and `ryu-manager` are unavailable. No live-performance claim is made.


## Dataset authority correction
- Explicitly locked the active pipeline to the newly supplied `dataset_all(1).csv` copied as `data/raw/dataset_all.csv`, verified by SHA-256.
- Removed `artifacts/legacy_previous_dataset/` from the deliverable and removed the misleading audit that treated an obsolete archived generator as the feature specification.
- Updated model decision, migration, schema, acceptance, README, and build-manifest documentation: only the ten canonical features and new dataset are valid.
- Added `scripts/validate_active_dataset.py` and a regression test for dataset hash, row count, and exact feature order.

## v6 research-validation milestone

- Corrected README/API contract documentation: `/predict` requires at least 16 real chronological rows and `stage_elapsed_seconds`; one-row example removed and replaced with a 16-row CSV example.
- Corrected active artifact documentation: API loads `stage_detector_improved.joblib` and `next_stage_classifier.joblib`; Markov is documented as baseline.
- Added `scripts/analyze_stage_failures.py` and `reports/stage_failure_analysis.json`. S0/S1 standardized mean differences are small across the ten features (absolute range ~0.02–0.12), computed on training runs only.
- Corrected next-stage sampling: all true stage-change targets are retained while persistence windows are subsampled. Validation transitions=156; held-out test transitions=357. Held-out transition-only accuracy=24.65%, macro-F1=13.73%. This remains weak and is not a reliable progression claim.
- Added regression test ensuring stride sampling never drops true transitions.
- Reverification: 13 tests expected after regression test; API smoke and authoritative dataset validation pass. Docker is not installed in this environment; Compose E2E remains unverified.
