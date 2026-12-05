# Build manifest

This bundle contains the active IntruSex-BH implementation, the newly supplied 92,631-row dataset, trained artifacts, evaluation outputs, the source research PDF, and the two supplied ZIP archives for provenance.

## Provenance and integrity

- `external/LAST.zip` is the user's original Mininet implementation. Its SHA-256 is recorded in `external/LAST.zip.sha256`; it is included byte-for-byte unchanged.
- `external/previous_IntruSex_implementation.zip` is the previous implementation archive supplied by the user.
- `docs/Behavioral_Signature_Low_Rate_Blackhole_SDN_Report_Final.pdf` is the supplied research specification.
- `data/raw/dataset_all.csv` is the supplied new dataset copied into the project.

## Active trained artifacts

The API loads `preprocessing.joblib`, `attack_detector.joblib`, `stage_detector_improved.joblib`, `next_stage_classifier.joblib`, `low_rate_intensity_regressor.joblib`, and `markov_model.json` under `artifacts/1ce/`. `stage_detector.joblib` is retained only as a compatibility artifact. Historical archives are quarantined for provenance only. They are not loaded, imported, executed, or used for training/evaluation. The active build and API use only `data/raw/dataset_all.csv` and the exact ten-feature contract in `data/schema.py`.

## Reproduction

Run `python build_new_models.py --data data/raw/dataset_all.csv --out artifacts/1ce`, then `pytest -q` and `python scripts/smoke_test.py`. Do not substitute an earlier dataset or legacy feature schema.

## v6 evaluation note

The next-stage training script retains all observed transitions and subsamples only persistence rows. Its current held-out transition-only macro-F1 is 13.73% over 357 transition observations; it remains an experimental component. `scripts/analyze_stage_failures.py` provides training-only S0/S1 feature-separability diagnostics. Docker end-to-end execution remains unverified.

## Markov runtime integration update

The active API's primary next-stage output uses `stage_probabilities @ transition_matrix`.
The separate feature-conditioned classifier is exposed only as a comparison. The
`/markov` endpoint exposes the trained matrix and duration metadata. Unit tests in
`tests/test_markov_runtime.py` validate stochastic rows and forbidden transitions.
