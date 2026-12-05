# Active Model Decision — New Dataset / 10 Features

## Authoritative inputs

All active models are trained and evaluated only on `data/raw/dataset_all.csv`, the newly supplied dataset. The model input vector is exactly the following ten features, in this order:

`NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI`

No older dataset, 14-feature vector, legacy checkpoint, or metric from an earlier experiment is valid evidence for the current pipeline.

## Production models

- **Attack detection:** the validation-selected Random Forest model in `artifacts/1ce/attack_detector.joblib`.
- **Current-stage classification:** the validation-selected calibrated ExtraTrees model in `artifacts/1ce/stage_detector_improved.joblib` (with `stage_detector.joblib` maintained as a compatibility artifact).
- **Low-rate intensity:** the separate regressor in `artifacts/1ce/low_rate_intensity_regressor.joblib`; `r_mal` is a target, never an attack/stage input feature.
- **Stage progression:** the constrained Markov transition model in `artifacts/1ce/markov_model.json`.
- **Duration:** training-run Weibull sojourn parameters in the same Markov metadata; held-out survival calibration remains outstanding.

## Evaluation discipline

Runs 1–6 are training, run 7 validation, and runs 8–9 held-out testing. Imputation, scaling, candidate selection, and calibration must not use held-out test runs. All reported metrics must be regenerated from the new dataset and active ten-feature schema. RED-SDS and 14-feature models retained in historical folders are not production models and are not comparable results for this pipeline.
